# StarryOS Debian rootfs 首次登录 shell 时自动跑黄金检查
if [ -x /opt/act/run_guest.sh ] && [ ! -e /tmp/.act_golden_done ]; then
    : > /tmp/.act_golden_done
    /opt/act/run_guest.sh
fi
