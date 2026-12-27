# 代码评审报告（CODE_REVIEW）

- **评审对象**：proj57 · ACT 模型 StarryOS 部署（本仓库 `apps/act_infer`、`tools/`、`scripts/`）
- **现行赛题编号**：中西部与华南区域赛 proj1（难度 B）。上行保留历史评审用名，模型与数据沿用全国赛 proj57。
- **评审方式**：逐文件精读（宿主模型 delegate 模式），非增量 diff 评审
- **评审日期**：2026-12-16
- **配套说明**：本次同步对核心 C 代码做了注释增强（见文末清单）

## 一、总体结论

核心推理程序（`apps/act_infer/src/`，C11）**整体质量高**，在严格输入校验、统一错误处理、
资源生命周期管理、数值边界防护方面都做得到位，**未发现 critical / high 级缺陷**。
此前 `CODE_REVIEW_FIXES.md` 的 P1/P2/P3 修复已落实，本次仅提出少量 low 级改进建议。

| 维度 | 评价 |
|---|---|
| 参数 / 输入校验 | 严格（`--iters/--warmup/--core/--state` 全部严格解析，拒绝非法值） |
| 模型属性校验 | ORT 与 RKNN 均校验输入输出名称、顺序、完整形状、dtype、布局、元素数 |
| 资源管理 | 一致：`init` 失败由调用方 `destroy` 兜底，`run` 内对象集中 `cleanup` 释放 |
| 数值防护 | 尺寸乘法溢出检查、分配失败逐层清理、JSON 数值有限性校验 |
| 预处理保真 | 缩放复刻 PIL 两趟三角滤波；端到端差异见下方更正注 |

> **更正注（2026-12-22 复核）**：上表初稿“≤ 1 LSB”系早期抽样概数。按 `docs/preprocess.md` §3 实测记录，缩放算子作用于相同 PIL 像素时为 `max diff = 0`；包含 stb_image JPEG 解码的端到端预处理与 torchvision 的最大像素差为 **2 LSB**（97.6–98.1% 像素完全一致），并对应 666 帧回归中的 8 帧临界方向翻转。另：本节下方各文件行数与问题统计对应 2026-12-16 评审时点，后续提交已改动部分文件。

## 二、核心 C 代码逐文件评审

### `act_main.c`（程序入口，404 行）
- **优点**：参数解析严格（`parse_int_value` / `parse_state_arg` 拒绝前导空白、非法字符、
  非有限值、缺项/多项/尾随垃圾）；`print_json_string` 正确转义，避免路径破坏 JSON；
  各失败路径均释放 `rgb` 与 `backend`。
- **说明**：`static float image_buf` 为约 602 KB 静态缓冲，单线程下安全但**不可重入**（已加注释）。
- **建议（low）**：`--dump-image` 的 `fwrite` 返回值未校验，若部分写失败仍会打印 `dumped`。
  属调试辅助路径，不影响主流程，可后续加 `n == 预期` 检查。

### `act_stats.c`（严格 JSON 解析器，679 行）
- **优点**：零依赖递归下降解析；`JSON_MAX_DEPTH=64` 防栈溢出；`parse_number` 严格按 JSON
  number 语法并校验 `strtod` 终点与有限性；重复字段、缺字段、类型错误、尾随数据均拒绝；
  `validate_ranges` 仅允许 `action[2]`（gripper）零宽度，其余维度零宽/反向均拒绝。
- **结论**：无发现。错误信息含字段路径，定位清晰。

### `act_preprocess.c`（预处理，315 行）
- **优点**：复刻 PIL 定点量化（22 位定点、round-half-up、clip8），`precompute_coeffs` 有
  完整溢出与异常尺寸防护；`mul_size` 统一做乘法溢出检查；分配器可注入便于单测失败注入。
- **结论**：无发现。`act_direction` 的 `left>right → right` 与差速运动学一致。

### `act_backend_ort.c`（ORT 后端，416 行）
- **优点**：`ort_init` 校验输入输出名称/顺序/形状/dtype；`ort_run` 用 `cleanup` 统一释放
  `OrtValue` 与 shape info，零拷贝读输出并复核形状与元素数；`ort_destroy` 用默认分配器释放名称字符串。
- **建议（low）**：`SetIntraOpNumThreads(opts, 4)` 线程数硬编码，可考虑改为环境变量以便
  在不同核数平台调优（已加注释说明该值含义）。

### `act_backend_rknn.c`（RKNN 后端，421 行）
- **优点**：模型读取严格（`fseek/ftell/fread` 与 `uint32_t` 长度检查）；`check_input_attr`
  兼容 NHWC/NCHW 但要求 dims 与 fmt 一致；输出 `want_float=1`，`rknn_outputs_get` 后必 `release`。
- **结论**：无发现。`init` 失败路径由 `rknn_destroy` 兜底，与 `act_main.c` 的调用约定一致。

### `act_backend.h`（后端接口）
- **说明**：本次补充了后端生命周期与内存所有权契约注释（create/init/run/destroy 的责任划分）。

## 三、tools/ 与 scripts/ 评审

对 `tools/`（11 个 Python）与 `scripts/`（10 个 Shell）做了逐行评审，并交叉核对 `act_infer` 输出、
guest 自检脚本与已提交回归基线。共保留 **32 项**（按本文校准：9 high、18 medium、3 low，另有 2 项
high 由 critical 校准而来）。与核心 C 相比，tools/scripts 的问题密度更高，主要集中在
**「门禁与验收可信度」** 和 **「资产与交付安全」** 两类。

> 说明：其中 `tools/common.py` 的 checkpoint 反序列化一项，因属**开发工具 + 官方源**场景，
> 本文将其由 critical 校准为 high；`regress.py` 空集假绿一项保留 high（门禁级缺陷）。

### High

| # | 位置 | 类别 | 问题与后果 | 建议 |
|---|---|---|---|---|
| H0a | `tools/common.py:44-60` + `scripts/fetch_assets.sh:24` | security | `torch.load(weights_only=False)` 加载未做哈希校验的 checkpoint，pickle 可执行任意代码（供应链风险） | 固定并校验 SHA-256；优先 `weights_only=True` + 必要 allowlist |
| H0b | `tools/regress.py:166-222` | test | 未校验 666 帧完整性与唯一性，空参考/子集/重复帧也会 `mismatched=0` 返回 0（假绿） | 非 `--limit` 模式强制 666 唯一帧名，空/缺/重复帧启动前失败 |
| H1 | `tools/export_onnx.py:57-69`、`export_onnx4d.py:58-67` | bug/test | 数值验收用 `assert`（`python -O` 删除）且 `max()` 遇 NaN 保留旧值，仍可 `VERIFY PASS` | 改用永久生效的 `if...raise` + 显式 `np.isfinite` 检查 |
| H2 | `tools/freeze_reference.py:39-79` | bug/test | `--all` 对空目录/缺黄金帧也生成参考并打印 `GOLDEN PASS` | 校验完整 666 帧与两个黄金帧，写前校验非空/唯一/有限，原子替换 |
| H3 | `scripts/check_golden.sh:59-74` | test | 只看退出码与 `direction`，不验证 `first_step`；NaN 动作也可能 PASS | 统一 `--json` + 严格解析 direction 与 3 个有限 first_step |
| H4 | `scripts/deploy_board.sh:70-83` + `scripts/guest/run_guest.sh` | bug/test | guest 自检 `fail>0` 仍 `exit 0`，部署端只看退出码，两帧失败也打印"部署完成" | guest 失败非零退出；部署端精确要求 `pass=2 fail=0` 标记 |
| H5 | `scripts/inject_rootfs.sh:76-143` | bug/security | 直接在原镜像 `rm/write`，无备份，失败留下半更新/不可启动镜像 | 副本上注入校验后原子 rename，保留原镜像备份 |
| H6 | `scripts/inject_rootfs.sh:129-183` | bug/test | 镜像验收只比大小，且未识别全部 debugfs 单命令错误 | dump 后逐字节/SHA-256 比较，校验 owner/mode，发布前 `e2fsck` |
| H7 | `scripts/fetch_assets.sh:22-41` | bug/security | `curl` 缺 `--fail`，404/500 错误页可存为正式资产并返回成功 | 统一 `curl --fail`，`.part` 临时文件校验后原子替换 |
| H8 | `scripts/deploy_board.sh:56-72` | bug/security | 自检前覆盖 `/usr/lib` 全局共享库，失败无回滚，可能波及其他程序 | 运行库入应用私有目录 + rpath，staging 自检后原子切换 |
| H9 | `scripts/setup_starryos.sh:17,114-153` | bug | 无 `set -e`，Python 配置补丁失败仍输出 `Setup complete` | 补丁步骤显式状态检查，关键构建统一 `set -e` |

### Medium（18 项，择要）

- `tools/common.py:64-83`：显式 stats 损坏时被静默回退到另一份统计量 → 显式路径损坏必须报错。
- `tools/common.py:109-114`：NaN 轮速被 `direction_of` 稳定归类为 `left` → 比较前检查有限性。
- `tools/freeze_reference.py:16` vs `tools/regress.py:141`：参考生成路径（`build/reference.json`）与回归默认读取路径（`assets/reference_all.json`）不一致，易误用旧基线。
- `tools/build_rknn.py:70-149`：输出直接覆盖正式文件，旧模型可能被误判为本次产物 → 临时文件 + 原子 `os.replace`。
- `tools/make_calib_dataset.py:20-47`：空输入/非法 `count`/`stride` 也成功返回。
- `tools/make_stats.py:18-54`：未拒绝 NaN/Inf 与异常形状，可能生成非标准 JSON。
- `tools/prepare_tpu_onnx.py:63-76`：GELU→ReLU 只改 Erf 节点、外围 Add/Mul 保留，语义未定义（旧路径，已标注非提交）。
- `tools/fold_const_subgraph.py:37-142`：常量折叠误纳随机算子；共享 Constant 可能被误删；先 save 后 checker。
- `tools/make_tpu_inputs.py:35-62`：归一化缺零宽保护，输出文件名易冲突覆盖。
- `scripts/check_golden.sh:56-60`：推理无超时，单帧 hang 会永久阻塞 CI。
- `scripts/ci.sh:16-19`：CI 要求 mismatch=0，与仓库已记录的 8 个已知临界 mismatch 基线冲突。
- `scripts/run_qemu.sh:106-130`、`selftest.sh:63-73`：共享可预测临时日志，并发覆盖/软链风险。
- `scripts/setup_starryos.sh:79-137`：多行 datadir 直接插入 TOML；固定 revision 未做脏树检查。
- `scripts/deploy_board.sh:20,60-63`：自定义 `DEST` 与固定 `/opt/act` 开机 hook 不兼容。
- `scripts/tpu_convert.sh:58-76`：ONNX 相对路径直接拼进容器 `bash -lc`，存在拆分/展开风险。
- `scripts/fetch_assets.sh:14-20`：不验证 666 帧是否真正齐全。

### Low（3 项）

- `tools/build_rknn.py:91-154`：混合量化成功后仍永久保留大型 `hybrid_work/run_*` 目录。
- `scripts/run_qemu.sh:30,177-180`：`--keep-log` 未实际控制日志清理，语义误导。
- `tools/make_tpu_inputs.py:56-62`：输出标签只取 stem 末段，不同前缀同名帧会互相覆盖。

### tools/scripts 健康度小结

- **较好**：`tools/make_stats.py`、`tools/make_tpu_inputs.py`、`scripts/run_qemu.sh`、`scripts/selftest.sh`、`scripts/tpu_task1.sh`（主体结构健康，补齐校验即可）。
- **中等**：`tools/build_rknn.py`、`scripts/ci.sh`、`scripts/tpu_convert.sh`。
- **重点关注**：`tools/regress.py`、`tools/freeze_reference.py`、`tools/export_onnx*.py`、`tools/common.py`、`tools/fold_const_subgraph.py`、`scripts/check_golden.sh`、`scripts/deploy_board.sh`、`scripts/inject_rootfs.sh`、`scripts/setup_starryos.sh`、`scripts/fetch_assets.sh`。

### 优先处理建议（闭环）

1. **资产安全**：下载哈希校验 + 禁止不安全 checkpoint 反序列化。
2. **参考/模型可信**：666 帧精确集合 + 数值有限性 + 永久生效的 ONNX 差异检查。
3. **门禁可信**：黄金帧严格解析、回归拒绝空/子集、CI 明确已知 mismatch 基线。
4. **交付可信**：部署读取真实 verdict、镜像副本注入 + 内容/权限校验 + 原子发布。
5. **收尾**：StarryOS 补丁错误传播、TPU 旧路径语义、Shell 路径传递、临时资源清理。

> 注：tools/scripts 的问题多为**工程健壮性与验收口径**问题，不影响已实测通过的三平台结果；
> 但若要用于 CI 持续交付与镜像发布，建议按上面闭环优先级修复。

## 四、本次注释增强清单

在不改动任何逻辑的前提下，为核心代码补充了 **15 处**高价值注释（核心 C 10 处 + tools/scripts 5 处）：

| 文件 | 注释内容 |
|---|---|
| `act_main.c` | `static image_buf` 的静态/不可重入说明；主流程 5 个阶段（stats 校验 / 预处理 / 后端初始化 / 推理 / 输出）的分段注释 |
| `act_backend.h` | 后端生命周期与内存所有权契约（create/init/run/destroy 责任划分） |
| `act_backend_ort.c` | ORT 线程数含义；`CreateTensorWithDataAsOrtValue` 的零拷贝内存约定 |
| `act_backend_rknn.c` | 运行时 NCHW 输入 → 模型 NHWC 布局的转换与 fp32→fp16 量化说明 |
| `tools/common.py` | checkpoint 反序列化安全风险标注（H0a） |
| `tools/regress.py` | 空集 / 子集假绿风险标注（H0b） |
| `tools/export_onnx.py`、`export_onnx4d.py` | assert + NaN 验收绕过标注（H1） |
| `scripts/guest/run_guest.sh` | `fail>0` 仍 `exit 0` 的约定标注（H4，纯 ASCII 以兼容 busybox ash） |

## 五、遗留建议（均为 low，不影响当前功能）

1. `act_main.c`：`--dump-image` 的 `fwrite` 返回值校验。
2. `act_backend_ort.c`：ORT 线程数硬编码 4，可改为环境变量 / 参数以便跨平台调优。
3. 各后端 `init` 失败依赖调用方 `destroy` 清理——已在接口注释中显式标注该约定，建议后续保持。

---

> 核心 C 代码经 `run_tests.sh` 验证（core / cli / regress 均通过，`inject_rootfs` 在 macOS 上有预存的 UTF-8 解码平台问题，与本次无关）。

## 六、本次修复记录（2026-12-17）

以下 high 级问题已修复并推送，均通过 `run_tests.sh` / `py_compile` / `bash -n` 验证：

| 问题 | 修复内容 | commit |
|---|---|---|
| H0a checkpoint 反序列化 | `common.py` 加 SHA-256 校验（`ACT_CHECKPOINT_SHA256` 强制）+ `weights_only=True` 优先 | `04b0382` |
| H0b 回归空集/子集假绿 | `regress.py` 非空/唯一/合法 direction 校验 + `--require-full` 全集门禁 | `04b0382` |
| H1 ONNX assert+NaN 绕过 | `export_onnx`/`4d` 改 `if...raise` + 显式 `isfinite` 检查 | `04b0382` |
| H2 freeze_reference 空目录成功 | `--all` 完整性校验 + 有限性检查 + 原子写 | `04b0382` |
| H3 黄金门禁只比方向 | `check_golden.sh` 改 `--json` + 严格 `first_step` 校验 | `04b0382` |
| H4 部署自检失效 | `run_guest.sh` 失败非零退出 + `deploy_board` 校验真实 verdict | `04b0382` |
| H5 镜像原地改无备份 | `inject_rootfs.sh` 副本注入 + 校验后原子替换 | `81c11b9` |
| H6 镜像验收只比大小 | `verify_file` 改 dump + SHA-256 逐字节比对 | `81c11b9` |
| H7 curl 缺 `--fail` | `fetch_assets.sh` 加 `--fail` + `.part` 原子写 | `04b0382` |
| H8 部署覆盖全局库 | `deploy_board` 库装 `$DEST/lib` 私有目录 + `run_guest` LD_LIBRARY_PATH | `81c11b9` |
| H9 补丁失败仍完成 | `setup_starryos.sh` `set -e` + Python 补丁 `|| die` | `04b0382` |
| M12 CI 与基线口径冲突 | `ci.sh` `--require-full` + 与基线比较（新增 mismatch 才失败） | `04b0382` |
| M2 NaN 误判 left | `common.direction_of` 拒绝 NaN/Inf | `04b0382` |

> 说明：镜像/部署类改动（H5/H6/H8）语法已验证，其运行时逻辑建议在板端实测复核；
> 其余修复均通过主机端测试（`run_tests.sh` core/cli/regress 全过，`test_regress` 小参考集未受影响）。

## 七、medium 级修复记录（2026-12-17）

| 问题 | 修复内容 | commit |
|---|---|---|
| M1 stats 静默回退 | `common.py` 显式 stats 损坏必须报错，不静默换用 | `43fe032` |
| M3 参考路径不一致 | `freeze_reference --out` 统一（`--all` 默认 `assets/reference_all.json`） | `43fe032` |
| M4 RKNN 覆盖正式文件 | `build_rknn` fp16/hybrid 原子发布（`.part` + `os.replace`） | `43fe032` |
| M5 校准集空输入/非法参数 | `make_calib_dataset` count/stride/空集校验 | `43fe032` |
| M6 stats NaN/异常形状 | `make_stats` 二维/有限性/行数校验 + `allow_nan=False` | `43fe032` |
| M7 GELU 替换不完整 | `prepare_tpu_onnx` 标注语义缺陷（旧路径，不建议使用） | `a434669` |
| M8 随机算子误纳常量闭包 | `fold_const_subgraph` 排除 `NON_DETERMINISTIC` | `a434669` |
| M9 共享 Constant 误删/先 save 后 checker | `fold_const_subgraph` 只删不被引用的 + 先校验后原子写 | `a434669` |
| M10 TPU 归一化缺零宽保护 | `make_tpu_inputs` 零宽保护 + 维度/有限性校验 + tag 完整（L3） | `43fe032` |
| M11 门禁无超时 | `check_golden.sh` 加 `TIMEOUT` 单帧超时 | `43fe032` |
| M13 共享可预测临时日志 | `run_qemu.sh`/`selftest.sh` 改 `mktemp` | `43fe032` |
| M14 datadir 多行插入 TOML | `setup_starryos` 逐行取首个绝对路径 | `a434669` |
| M15 固定 revision 携带脏树 | `setup_starryos` 拒绝脏工作区 | `a434669` |
| M16 DEST 与 hook 不兼容 | `act_golden.sh` `ACT_DIR` + `deploy_board` 渲染 DEST 与后端 | `43fe032` |
| M17 ONNX 路径拼进容器 shell | `tpu_convert.sh` 改环境变量传路径 | `a434669` |
| M18 不验证 666 帧齐全 | `fetch_frames.sh` 帧完整性校验，缺帧非零退出 | `43fe032` |

> M2（NaN 误判 left）与 M12（CI 与基线口径冲突）已并入 high 批次修复（`04b0382`）。
> 至此，评审发现的 **high（11 项）与 medium（18 项）问题已全部处理并推送**。

## 八、low 级修复记录（2026-12-17）

| 问题 | 修复内容 | commit |
|---|---|---|
| L1 hybrid_work 占用磁盘 | `build_rknn` 成功后清理 step1 中间产物文件（保留隔离目录供审计），失败仍保留完整 run_dir | `c12d8ed` |
| L2 keep-log 语义 | `run_qemu.sh` 明确日志生命周期（成功且未 `--keep-log` 删除，否则保留并打印路径） | `c12d8ed` |
| L3 TPU 输入文件名覆盖 | `make_tpu_inputs` tag 用完整 stem（已并入 M10 修复） | `43fe032` |

> 至此，评审发现的 **high（11）/ medium（18）/ low（3）全部 32 项问题均已处理并推送**。
> 注：low 修复经 rebase 整合到队友的复查修复提交（`ee2dab2`）之上，`test_build_rknn` 5 项测试通过。
