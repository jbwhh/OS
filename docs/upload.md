# 上传到 GitLab

仓库当前 102 MB，其中 `models/act_fp16.rknn`（98 MB）接近 GitLab 默认的
单文件 100 MB 上限。以下两种方式任选。

## 方式 A：启用 Git LFS（推荐）

```bash
cd act_infer-proj57
git lfs install
git lfs track "models/*.rknn"     # 已在 .gitattributes 中配置
git add .gitattributes
git add models/act_fp16.rknn
git commit -m "models: 改用 Git LFS 托管 rknn 模型"

git remote add origin <你的 GitLab 仓库地址>
git push -u origin main
```

GitLab 项目需在 **Settings → General → Visibility → Git Large File Storage** 中开启 LFS
（GitLab 15.0 起社区版也支持）。

## 方式 B：不提交模型文件

如果评审核验不要求仓库内含模型，可只提交代码与文档，模型由脚本生成：

```bash
git rm --cached models/act_fp16.rknn
echo "models/*.rknn" >> .gitignore
git commit -m "models: 改为脚本生成，不入库"
```

生成方式见 `README.md`（需官方 checkpoint + 校准集）。

## 方式 C：分片提交（无需 LFS）

```bash
split -b 50M models/act_fp16.rknn models/act_fp16.rknn.part.
git add models/act_fp16.rknn.part.*
git commit -m "models: rknn 分片"
```

板端还原：
```bash
cat models/act_fp16.rknn.part.* > models/act_fp16.rknn
```

## 推送后自检

```bash
# 干净克隆并跑门禁
git clone <仓库地址> /tmp/check && cd /tmp/check
cmake -S act_infer -B build -DACT_BACKEND_RKNN=ON && cmake --build build -j8
export LD_LIBRARY_PATH=$PWD/act_infer/third_party/rknpu2:$LD_LIBRARY_PATH
bash scripts/check_golden.sh ./build/act_infer rknn models/act_fp16.rknn
```

预期输出 `GOLDEN PASS (2/2) backend=rknn`。
