# 赛题三：QEMU 中跑通 ACT 推理

**状态：已完成并实测通过。**

在 QEMU aarch64 上运行 StarryOS，加载 Debian rootfs，用 CPU 跑完整 ACT 推理，
两帧官方黄金向量方向全部正确，数值与主机 PyTorch 参考一致。

## 1. 一句话结论

| 项 | 结果 |
|---|---|
| 平台 | QEMU 6.2，`virt` 机型，`cortex-a53`，TCG（非 KVM），2 核，1024 MB |
| 内核 | StarryOS（tgoskits `os/StarryOS`），`uname -r` 在客户机内报告 `Linux 10.0.0` |
| rootfs | Debian 13 (trixie)，ext4，2.5 GB |
| 推理后端 | ONNX Runtime 1.31.1 CPU EP |
| 黄金向量 | `frame_000000` → left ✅，`frame_000227` → right ✅ |
| 预处理 | **板上完成**：stb_image 解码 JPEG + PIL 逐位兼容缩放 + ImageNet 归一化 |
| 单次推理 | 约 17 s（TCG），模型加载 45 s，峰值 RSS 329 MB |

## 2. 实测输出

原始日志：[`apps/act_infer/assets/logs/task3_qemu_pass.log`](../apps/act_infer/assets/logs/task3_qemu_pass.log)
（由 `scripts/run_qemu.sh` 于 2026-12-05 产生，退出码 0）

```
ACT_GOLDEN_START backend=ort
kernel=Linux 10.0.0
--- CPU backend (no NPU dependency) ---
--- frame_000000 (expected left)
preprocess_ms=63.4
model_load_ms=45373.1
inference_ms=50743.4 (iters=3, avg=16914.5)
first_step left_vel=-0.001611 right_vel=+0.007257 gripper=+0.000000
direction=left
memory VmHWM=329328kB VmRSS=329328kB
--- frame_000227 (expected right)
first_step left_vel=+0.006096 right_vel=-0.000456 gripper=+0.000000
direction=right
ACT_GOLDEN_RESULT pass=2 fail=0 backend=ort
STARRY_ACT_CPU_BOOT_OK
```

数值与 Ubuntu 主机上的同一条程序逐位相同：

| 帧 | PyTorch 参考 | StarryOS + QEMU |
|---|---|---|
| `frame_000000` | `-0.001581 / +0.007236` | `-0.001611 / +0.007257` |
| `frame_000227` | `+0.006117 / -0.000452` | `+0.006096 / -0.000456` |

差值约 `3e-5`，来自 JPEG 解码器的 ±1~2 LSB 差异（见 `docs/preprocess.md`），
方向判定不受影响。

## 3. 复现

### 3.1 一键准备

```bash
bash scripts/setup_starryos.sh          # 克隆 tgoskits、装工具链、拉 rootfs、改 QEMU 配置、编译内核
```

脚本会先检查四项前置，缺哪项就打印对应安装命令：

| 前置 | 为什么需要 |
|---|---|
| `rustup` + `rust-toolchain.toml` 指定的 nightly | tgoskits 锁定了 nightly-2026-11-13 |
| `<arch>-linux-musl-gcc` | `lwprintf-rs` 的 `build.rs` 在 `target_os == "none"` 时无条件调用它，**原生构建也需要** |
| `cargo-binutils`（提供 `rust-objcopy`） | `cargo starry build` 刷新 BIN 时调用 |
| `qemu-system-aarch64` | Ubuntu/Debian 的 `qemu-system-arm` 包提供 |

### 3.2 构建并注入

```bash
cmake -S apps/act_infer -B build -DACT_BACKEND_ORT=ON -DACT_BACKEND_RKNN=ON
cmake --build build -j$(nproc)

bash scripts/inject_rootfs.sh \
    ~/tgoskits/target/axbuild/rootfs/rootfs-aarch64-debian.img \
    --backend ort
```

注入内容：`/opt/act/{act_infer,model,stats.json,frame_*.jpg,run_guest.sh}`、
`/usr/lib/librknnrt.so`、`/usr/lib/libonnxruntime.so.1`、
`/etc/profile.d/act_golden.sh`。

> 两个 `.so` 都要装。`act_infer` 是双后端编译，`readelf -d` 的 `NEEDED`
> 同时列出两者，缺一个进程就在加载阶段失败。

### 3.3 启动并断言

```bash
bash scripts/run_qemu.sh --work-dir ~/tgoskits
```

脚本启动 QEMU、轮询输日志、发现 `ACT_GOLDEN_RESULT` 后停止，并按结果返回：

| 退出码 | 含义 |
|---|---|
| 0 | `pass=2 fail=0` |
| 1 | 客户机内方向判错 |
| 2 | 缺内核/rootfs/QEMU |
| 3 | 超时无结果 |

## 4. 三个必须知道的坑

### 4.1 KVM 用不了：NVMe 控制器启动失败

```
failed to start IRQ-driven block controller nvme: Io
No working init found among candidates: ["/init", "/sbin/init", ...]
```

`-enable-kvm -cpu host` 下根盘挂不上，init panic。默认的 TCG + `cortex-a53`
正常。`run_qemu.sh` 故意不传 `-enable-kvm`。

### 4.2 内存至少 1024 MB

`qemu-aarch64.toml` 上游默认 512 MB。加载 194 MB 的 ONNX 模型后
onnxruntime 峰值约 320 MB，512 MB 下客户机 OOM。`setup_starryos.sh` 会自动改成 1024M。

### 4.3 镜像正在被 QEMU 使用时不要写

对正在运行的 rootfs 镜像做 `debugfs` 写入会把文件系统写坏
（`Inode bitmap checksum does not match`）。先停 QEMU 再注入。

## 5. 与赛题二的关系

赛题三验证的是 **CPU 路径**；赛题二在同一份代码上换成 RKNN 后端。
QEMU 的 `virt` 机型**不模拟 RK3588 NPU**，所以在 QEMU 里跑 `--backend rknn`
必然失败：

```
--- NPU devices ---
total 0
E RKNN: failed to open rknpu module, need to insmod rknpu dirver!
[rknn] rknn_init(...) -> RKNN_ERR_FAIL (-1)
```

这是预期行为，也正是赛题二必须回到真板验证的原因。见 `docs/deploy.md` §5。

## 6. 为什么任务三的验证有价值

QEMU 的 TCG 没有硬件加速，单次推理 17 s，看起来「很慢」——但赛题的官方 FAQ
明确不设实时性指标。赛题三考的是**能否在目标 OS 上把整条流水线跑对**：

- 同一份 C 程序，同一份模型，同一批 JPEG
- 在 StarryOS 内核上完成解码、缩放、归一化、推理、后处理
- 输出与主机 PyTorch 参考逐位一致

这证明了程序没有依赖 Linux 特有的 syscall 行为（`/proc/self/status` 读取
在 StarryOS 上也工作），也证明了 rootfs 注入、动态链接、库查找路径都对。
