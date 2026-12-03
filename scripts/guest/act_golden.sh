# StarryOS / Debian rootfs 首次登录时自动跑黄金向量自检。
# 由 scripts/inject_rootfs.sh 注入到 /etc/profile.d/act_golden.sh。
#
# 用 /tmp 下的标记避免每次登录都重跑；删掉标记即可再次触发。
if [ -x /opt/act/run_guest.sh ] && [ ! -e /tmp/.act_golden_done ]; then
    : > /tmp/.act_golden_done
    /opt/act/run_guest.sh rknn 2>&1 | tee /tmp/act_golden.log
fi
