# 上传到 GitLab

先把体积说清楚，避免按体积选错方案（实测值，非估算）：

| 项 | 值 |
|---|---|
| `git count-objects -vH` → `size-pack`（克隆要下载的量） | **98.68 MiB** |
| 最大单文件 `models/act_fp16.rknn` | 101,865,934 B = **97.15 MiB** |
| 已跟踪文件合计（`git ls-files` + `stat`） | 132.2 MiB |

GitLab 的单文件上限 100 MB 按 100 MiB（104,857,600 B）计算，模型文件在限内，
**直接推送即可**。只有在目标平台把上限解释为 100 MB 十进制（100,000,000 B），
或管理员调低了限制时，才需要下面的方式 B / C。

## 方式 A：直接推送（推荐，先试这个）

```bash
cd deliver
git remote add origin <你的 GitLab 仓库地址>
git push -u origin master        # 本仓库默认分支是 master
```

若平台默认分支是 `main`，先改名再推：

```bash
git branch -m master main
git push -u origin main
```

推送失败并提示单文件超限时，再往下看。

## 方式 B：Git LFS（平台限 100 MB 十进制时）

注意：**不是 `git lfs track` + `git add` 就能生效**。98 MB 的 blob 已经在历史提交里，
仅加 `.gitattributes` 只会让新提交存指针，旧 blob 仍留在 pack 中，仓库不会变小。
必须先改写历史：

```bash
git lfs install
git lfs migrate import --include="models/*.rknn" --everything
git remote add origin <地址>
git push -u origin master
```

平台侧需开启 LFS（**Settings → General → Visibility → Git Large File Storage**，
GitLab 15.0 起社区版也支持）。

> LFS 的真实代价：评审机器若没装 `git-lfs`，克隆下来拿到的是 130 字节的指针文件，
> 模型不可用。除非平台拒绝普通推送，否则不要用。

## 方式 C：分片提交（不支持 LFS 且限单文件）

```bash
split -b 50M models/act_fp16.rknn models/act_fp16.rknn.part.
git add models/act_fp16.rknn.part.*
git commit -m "models: rknn 分片"
```

板端还原：

```bash
cat models/act_fp16.rknn.part.* > models/act_fp16.rknn
```

缺点：门禁脚本拿到的是分片，评审需先执行还原，多一步手工操作。

## 方式 D：不提交模型文件

如果评审核验不要求仓库内含模型，只提交代码与文档，模型由脚本生成：

```bash
git rm --cached models/act_fp16.rknn
echo "models/*.rknn" >> .gitignore
git commit -m "models: 改为脚本生成，不入库"
```

生成方式见 `README.md` 的「模型生成」一节（需官方 checkpoint + 校准集 + RKNN Toolkit2）。

## 推送后自检

在**另一台机器**（或至少另一个目录）干净克隆，确认仓库自包含：

```bash
git clone <仓库地址> /tmp/check && cd /tmp/check
cmake -S act_infer -B build -DACT_BACKEND_RKNN=ON && cmake --build build -j8
export LD_LIBRARY_PATH=$PWD/act_infer/third_party/rknpu2:$LD_LIBRARY_PATH
bash scripts/check_golden.sh ./build/act_infer rknn models/act_fp16.rknn
bash scripts/selftest.sh
```

预期：

```
GOLDEN PASS (2/2) backend=rknn
SELFTEST PASS (40 checks)
```

只在 `rknn` 单后端下构建即可验证上传完整性；CPU 路径需要另行生成 194 MB 的
`models/act.onnx`（不入库），见 `README.md`。
