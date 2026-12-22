# 上传到 GitHub

> **历史备忘说明**：本文件为早期向 GitHub 推送时的内部操作记录，保留作过程存档，不作为评委复现指南。当前提交以 EduX GitLab（`main` 分支）为准：`act_fp16.rknn` 已拆分为 3 个 <50 MB 分块入库并由脚本自动拼接，ORT/RKNN 运行库已随仓库附带；`model.pt`、ONNX 与 SG2002 `cvimodel` 由脚本/容器生成。体积与路径以根目录 `README.md` 与 `docs/metrics.md` 为准。文中旧引用 README「模型生成」一节现对应 `docs/deploy.md` §4。

先把体积说清楚，避免按体积选错方案（实测值，非估算）：

| 项 | 值 |
|---|---|
| `git count-objects -vH` → `size-pack`（克隆要下载的量） | **98.68 MiB** |
| 最大单文件 `apps/act_infer/models/act_fp16.rknn` | 101,865,934 B = **97.15 MiB** |
| 已跟踪文件合计（`git ls-files` + `stat`） | 132.2 MiB |

GitHub 单文件硬上限 100 MiB（104,857,600 B），模型文件在限内，**直接推送即可**。
`apps/act_infer/models/*.onnx`、`build/` 等已在 `.gitignore` 中，不会把 194 MB 的 ONNX 推上去。

> 注意：GitHub 自 2021 年起**不再支持用账户密码做 Git 认证**。
> 推送需要使用 Personal Access Token（PAT）或 SSH key，不能用登录密码。

## 方式 A：直接推送（推荐）

1. 在 GitHub 生成令牌：**Settings → Developer settings → Personal access tokens**。
   - 经典令牌（classic）：勾选 `repo` 权限即可。
   - 细粒度令牌（fine-grained）：Repository access 选 `jbwhh/OS`，Permissions 给
     `Contents: Read and write`。
2. 推送时用户名填 GitHub 用户名，密码填令牌：

```bash
cd deliver
git remote add origin https://github.com/jbwhh/OS.git
git push -u origin main        # 本仓库默认分支已改为 main
```

首次推送会提示输入用户名/令牌；也可以把令牌交给 git 凭据缓存，
或使用 `gh auth login` 后让 gh 配置凭据助手。不要把令牌写进仓库或命令历史。

若远端仓库在创建时已经初始化了 `main`（带 README 等），需要先合入远端提交：

```bash
git pull --rebase origin main
git push -u origin main
```

## 方式 B：Git LFS（远端拒绝 97.15 MiB 文件时才用）

GitHub 免费账户含 1 GB LFS 存储与 1 GB/月流量，本仓库模型约 98 MB，够用。
但必须改写历史，仅追加 `.gitattributes` 不会让已提交的 blob 变小：

```bash
git lfs install
git lfs migrate import --include="apps/act_infer/models/*.rknn" --everything
git remote add origin https://github.com/jbwhh/OS.git
git push -u origin main
```

> LFS 的真实代价：评审机器若没装 `git-lfs`，克隆下来拿到的是 130 字节的指针文件，
> 模型不可用。除非远端拒绝普通推送，否则不要用。使用前需恢复 `.gitattributes`
> 中的 `apps/act_infer/models/*.rknn filter=lfs diff=lfs merge=lfs -text`。

## 方式 C：不提交模型文件

如果评审核验不要求仓库内含模型，只提交代码与文档，模型由脚本生成：

```bash
git rm --cached apps/act_infer/models/act_fp16.rknn
echo "apps/act_infer/models/*.rknn" >> .gitignore
git commit -m "models: 改为脚本生成，不入库"
```

生成方式见 `README.md` 的「模型生成」一节（需官方 checkpoint + 校准集 + RKNN Toolkit2）。

## 推送后自检

在**另一台机器**（或至少另一个目录）干净克隆，确认仓库自包含：

```bash
git clone https://github.com/jbwhh/OS.git /tmp/check && cd /tmp/check
cmake -S apps/act_infer -B build -DACT_BACKEND_RKNN=ON && cmake --build build -j8
export LD_LIBRARY_PATH=$PWD/apps/act_infer/third_party/rknpu2:$LD_LIBRARY_PATH
bash scripts/check_golden.sh ./build/act_infer rknn apps/act_infer/models/act_fp16.rknn
bash scripts/selftest.sh
```

预期：

```
GOLDEN PASS (2/2) backend=rknn
SELFTEST PASS (56 checks)
```

只在 `rknn` 单后端下构建即可验证上传完整性；CPU 路径需要另行生成 194 MB 的
`apps/act_infer/models/act.onnx`（不入库），见 `README.md`。
