# 部署指南

## 1. 环境

| 项 | 版本 |
|---|---|
| 板卡 | 鲁班猫5 V2（Embedfire LubanCat-5 V2，RK3588） |
| 系统（真板） | Ubuntu 22.04.5 LTS，内核 6.1.172，aarch64 |
| 系统（QEMU） | StarryOS（tgoskits `os/StarryOS`），Debian 13 trixie rootfs |
| Rust | nightly-2026-11-13（tgoskits `rust-toolchain.toml` 指定） |
| ONNX Runtime | 1.31.1，官方 aarch64 预编译包 |
| RKNN | rknn-toolkit2 2.5.0，librknnrt 2.5.0，NPU 驱动 0.9.8 |
| QEMU | 6.2（apt 包本地解包，无需 root） |

## 2. 真板（RK3588）部署

```bash
# 1) 编译（两个后端一起编，得到单一可执行文件）
cmake -S act_infer -B build -DACT_BACKEND_ORT=ON -DACT_BACKEND_RKNN=ON
cmake --build build -j8

# 2) 运行库路径
export LD_LIBRARY_PATH=$PWD/third_party/onnxruntime/lib/aarch64:$PWD/act_infer/third_party/rknpu2:$LD_LIBRARY_PATH

# 3) CPU 后端
./build/act_infer --backend ort --model models/act.onnx \
  --stats assets/stats.json --image assets/frame_000000.jpg --iters 3

# 4) NPU 后端（三核）
./build/act_infer --backend rknn --model models/act_fp16.rknn \
  --stats assets/stats.json --image assets/frame_000000.jpg --core 3 --iters 3

# 5) 门禁
bash scripts/check_golden.sh ./build/act_infer rknn models/act_fp16.rknn
```

NPU 设备：`/dev/dri/card2`，驱动名 `RKNPU`，设备树节点 `/npu@fdab0000`
（`compatible = "rockchip,rk3588-rknpu"`）。运行时需要 `video` 组权限。

## 3. QEMU（StarryOS，任务三）

### 3.1 准备 rootfs 与内核

```bash
cd tgoskits
cargo starry defconfig qemu-aarch64
cargo xtask image pull rootfs-aarch64-debian.img   # 343 MB 压缩包，解压后 2.5 GB
cargo starry build
```

`os/StarryOS/configs/qemu/qemu-aarch64.toml` 需要补两项（本仓库 `scripts/` 提供生成脚本）：
- `-L <QEMU 数据目录>`，指向解包出来的 `usr/share/qemu`
- `-m 1024M`（默认 512M 在加载 194 MB 模型时会 OOM）

### 3.2 注入程序与模型

```bash
bash scripts/inject_rootfs.sh <rootfs.img>
```

注入内容：
```
/opt/act/act_infer
/opt/act/act.onnx
/opt/act/inputs/frame_00000{0,227}_{image,state}.bin
/opt/act/run_guest.sh
/etc/profile.d/act_golden.sh      # 首次登录自动跑黄金检查
/usr/lib/aarch64-linux-gnu/libonnxruntime.so.1.31.1
```

`act_infer` 需要在 rootfs 内能解析到 `libonnxruntime.so.1`，用 `RUNPATH=$ORIGIN`
或把库放到 `/usr/lib/aarch64-linux-gnu/`。

### 3.3 启动

```bash
cargo starry qemu --rootfs rootfs-aarch64-debian.img --smp 2
```

**已知限制**：KVM 模式下 NVMe 中断初始化失败
（`failed to start IRQ-driven block controller nvme: Io`），必须用默认 TCG。
TCG 下单次推理 25.7 s，模型加载 23–37 s，属正常范围（官方 FAQ 不设实时性指标）。

实测输出：

```
ACT_GOLDEN_START
--- frame_000000 (expected left)
inference_ms=77359.1 (iters=3, avg=25786.4)
first_step left_vel=-0.001581 right_vel=+0.007236 gripper=+0.000000
direction=left
--- frame_000227 (expected right)
inference_step left_vel=+0.006117 right_vel=-0.000452 gripper=+0.000000
direction=right
ACT_GOLDEN_RESULT pass=2 fail=0
```

## 4. 模型转换流程

```bash
# ONNX（5D，对齐官方 notebook）
python tools/freeze_reference.py        # -> build/reference.json
python tools/export_onnx.py             # -> build/act.onnx (194 MB)

# ONNX（4D，RKNN 用）
python tools/export_onnx4d.py           # -> build/act_4d.onnx

# 校准集（用真实 state，不是常量 0）
python tools/make_calib_dataset.py --count 128

# RKNN
python tools/build_rknn.py fp16   --onnx build/act_4d.onnx --out models/act_fp16.rknn
python3 tools/build_rknn.py hybrid --onnx build/act_4d.onnx --out models/act_hybrid.rknn \
                                  --calib build/rknn/calib/dataset.txt
```

## 5. 待完成项

- **验证 B**：鲁班猫5 真板启动 StarryOS 需要 1500000 波特率 USB-TTL 串口线，
  当前未接线。DTB 需从 `/sys/firmware/fdt` 导出后替换 tgoskits 的
  `orangepi-5-plus.dtb`，U-Boot 参数见 `os/StarryOS/configs/board/orangepi-5-plus-uboot.toml`。
