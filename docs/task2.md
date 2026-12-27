# 赛题二：RK3588 NPU（Linux + StarryOS）

**[直接查看 RK3588 StarryOS 黄金两帧验收与串口节选](#rk-evidence)**

| 路径 | 结果 |
|---|---|
| 鲁班猫5 V2 + Ubuntu 22.04（Linux） | 正式 FP16 全量方向正确数：libjpeg 665/666，旧 stb_image 658/666。[解码器对照（第 28–33 行）](regression.md#最新修复结果libjpeg-后端rk3588本次实测) |
| 鲁班猫5 V2 + StarryOS（v1.4 FIT） | 两帧方向全对（left/right），`rc=0`；55.7 / 51.6 ms |
| 鲁班猫5 V2 + StarryOS（v1.4 FIT，分组混合候选） | 两帧方向全对，`rc=0`；70.3 / 42.3 ms，见 §3.5 |

## 1. FP16 历史黄金向量与全量回归

| 帧 | 期望 | Ubuntu + RKNN | StarryOS + RKNN（v1.4） |
|---|---|---|---|
| `frame_000000` | left | `-0.001599 / +0.007373` ✅ | `-0.001599 / +0.007373` ✅ |
| `frame_000227` | right | `+0.006201 / -0.000391` ✅ | `+0.006201 / -0.000391` ✅ |

旧 stb_image 解码的 666 帧回归（Ubuntu）：一致率 **98.80%（658/666）**，非临界帧 **100%（623/623）**，
8 个误判帧全部落在参考 `|left-right| < 5e-4` 的临界带内，来自 JPEG 解码差异，
与量化无关（详见 [regression.md](regression.md)）。

## 2. Linux 路径

```bash
bash scripts/fetch_assets.sh --frames
bash scripts/ci.sh          # 构建 + 黄金门禁 + 666 帧回归
```

性能（鲁班猫5 V2，`--iters 1`，core 3）：

| 后端 | 模型加载 | 单次推理 | 内存（稳态/峰值） |
|---|---|---|---|
| RKNN fp16 | 210 ms | **17–19 ms** | 110 / 207 MB |
| ORT CPU | 550 ms | 72 ms | 294 / 294 MB |

1000 次连续推理无内存增长（见 [metrics.md](metrics.md) §8）。

## 3. StarryOS 路径（v1.4）

### 3.1 验收结果

FIT：`/boot/starry.fit`，11,386,088 B，md5 `c7ea6bf7cd82a16c760269ecc97be8cb`。

| 帧 | 结果 | model_load | inference（3 iters avg） | rc |
|---|---|---|---|---|
| `frame_000000` | left | 3015.1 ms | 55.7 ms | 0 |
| `frame_000227` | right | 1796.4 ms | 51.6 ms | 0 |

StarryOS 比 Linux 慢（模型加载 9–16×、推理 2.4×），但输出数值完全一致。

### 3.2 根因：rknpu 的 64 MiB 单次分配上限

`drivers/npu/rockchip-npu/src/gem.rs`：

```rust
const MAX_ALLOCATION_BYTES: usize = 64 * 1024 * 1024;   // :47
...
if allocation_size > MAX_ALLOCATION_BYTES {              // :206
    return Err(RknpuError::OutOfMemory);
}
```

ACT 模型单次请求 `101,302,912 B`（96.6 MiB），在大小检查处直接返回 `ENOMEM`，
**没有进入物理内存分配**。因此调整 `reserved-memory/cma`、看碎片都无效。
底层条件本足够：buddy `MAX_ORDER=20`（可到 4 GB 连续块）、owner 预算 256 MiB、
device 预算 512 MiB。

修复：上限 64 MiB → **128 MiB**，重编内核并重打 FIT。
补丁：[`tools/lubancat/rknpu-alloc-cap.patch`](../tools/lubancat/rknpu-alloc-cap.patch)。

### 3.3 启动流程（该 U-Boot 的 FIT `bootm` 有缺陷）

该版本 U-Boot（`next-dev, Oct 17 2026`）直接 `bootm` FIT 会报
`bootm can't read dtb, ret=-1`；同时 FIT 内 dtb 的 `/chosen` 带旧 initrd 和
`root=LABEL=writable`。因此用 `booti` 手工启动：

```
ext4load mmc 0:2 0x52000000 /boot/starry.fit
fdt addr 0x52a881d0
fdt set /chosen bootargs "root=/dev/mmcblk0p2 rw console=ttyS2,1500000 init=/opt/act/starry_init"
fdt rm /chosen linux,initrd-start
fdt rm /chosen linux,initrd-end
cp 0x520000d0 0x40080000 0xa88000
booti 0x40080000 - 0x52a881d0
```

- eMMC 为 `mmc 0`，根分区 `0:2`
- kernel 在 FIT 内偏移 `0xd0`、大小 `0xa88000`、load/entry `0x40080000`
- dtb 在 `0x52a881d0`
- 必须删除 `linux,initrd-*`，否则 `host initramfs unpack failed: UnsupportedCompression`
- `bootargs` 必须写进 dtb 的 `/chosen`；U-Boot 环境变量不生效

`init=/opt/act/starry_init` 是静态 aarch64 程序：跑两帧、打印结果、`reboot`，
不依赖交互式 shell（源码在 [`tools/lubancat/starry_init.c`](../tools/lubancat/starry_init.c)）。

### 3.4 部署注意

`/etc/profile.d/act_golden.sh` 曾出现 `ACT_BACKEND=@ACT_BACKEND@`（占位符未替换），
导致登录自检必然失败。`scripts/inject_rootfs.sh` 现在会替换为 `--backend` 的值；
手工部署时确认 `ACT_BACKEND=rknn`。

### 3.5 分组混合候选真板复测（2026-12-24）

在 `c3555f2` 上使用上述 v1.4 FIT 和链接 libjpeg 的 `build/act_infer`。
候选仅对 `backbone.6.1` 和 `backbone.7.1` 使用 INT8。部署前后核对
`build/rknn/candidates/backbone_tail_int8/model.rknn` 与 `/opt/act_candidate/model`
的 SHA-256 均为 `8d05a4d79cb0e6610e54bceb35a4f9dd50469517568f143b2585189a8748715d`。
正式 `/opt/act/model` 保持 FP16。

| JPEG | Ubuntu / StarryOS 首步左、右轮速（打印值一致） | StarryOS 方向 | 预处理 | 加载 | 推理（3 次均值） | rc |
|---|---|---|---:|---:|---:|---:|
| `frame_000000` | `-0.001526 / +0.007324` | left | 5.2 ms | 2855.6 ms | 70.3 ms | 0 |
| `frame_000227` | `+0.006201 / -0.000391` | right | 5.3 ms | 1603.6 ms | 42.3 ms | 0 |

复测时使用独立目录，含 `act_infer`、`model`、`stats.json`、两张 JPEG、
`run_guest.sh` 和 `lib/{librknnrt.so,libonnxruntime.so.1}`。先在 Ubuntu 执行
`/opt/act_candidate/run_guest.sh rknn`，确认 `ACT_GOLDEN_RESULT pass=2 fail=0`。
原始 `starry_init.c` 固定读取 `/opt/act`，不能直接复用正式启动程序。
从仓库根目录单独编译候选启动程序：

```bash
sed 's|/opt/act/|/opt/act_candidate/|g;s|"/usr/lib"|"/opt/act_candidate/lib:/usr/lib:/usr/lib/aarch64-linux-gnu"|' \
  tools/lubancat/starry_init.c | sudo gcc -static -O2 -x c - -o /opt/act_candidate/starry_init
```

核对 FIT 大小和 MD5 与 §3.1 一致后，按 §3.3 手工启动，仅将 `init=` 改为
`init=/opt/act_candidate/starry_init`，不保存 U-Boot 环境。[候选模型的串口节选见证据区。](#rk-evidence)

`starry_init` 只打印返回码，不检查方向。此处对照黄金方向逐帧核验，结果 **2/2**。
测试后自动重启，串口回到 `lubancat login:`。**666/666 是 Ubuntu 的 libjpeg
回归结果**，本次没有在 StarryOS 跑全量回归，也不能据两帧计时认定提速。

## 4. 上游建议

1. rknpu 的 `MAX_ALLOCATION_BYTES` 提高到 ≥128 MiB，或按 `MAX_OWNER_BYTES` 动态计算。
2. 修复该 U-Boot 的 FIT `bootm` 路径。
3. FIT 打包时不要固化 `/chosen` 的 `linux,initrd-*` 与发行版 bootargs。
4. StarryOS 的模型加载/推理耗时值得后续排查（IO/内存路径）。

<a name="rk-evidence"></a>

## 5. RK3588 StarryOS 验收证据

**正式 FP16，2/2 黄金帧方向正确。** `frame_000000` 左转，`frame_000227` 右转，退出码均为 0。两帧各运行 3 次，单次推理均值依次为 **55.7 ms、51.6 ms**。完整 666 帧原始串口日志未入库，RK3588 StarryOS 仅报告两帧验收。[部署验收表（第 366–372 行）](deploy.md#55-v14-验收结果2026-12-13)

**混合量化实验候选，独立部署于 `/opt/act_candidate`。** 以下串口节选来自本页第 102–117 行所述复测，保留了逐帧方向与返回码。正式 FP16 的两帧原始串口文件未入库。

```text
STARRY_TASK2_START
[ 63.839260 1:4294967350 starry_kernel::pseudofs::dev::card1:635] rknpu_driver_ioctl: op = Submit
backend=rknn-npu image=/opt/act_candidate/frame_000000.jpg
direction=left
STARRY_TASK2_DONE 000000 rc=0
backend=rknn-npu image=/opt/act_candidate/frame_000227.jpg
direction=right
STARRY_TASK2_DONE 000227 rc=0
STARRY_TASK2_ALL_DONE
```

Ubuntu 重启后的两帧自检另有[完整日志，第 54 行](../apps/act_infer/assets/logs/task2_ubuntu_freshboot.log#L54)。
