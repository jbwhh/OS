# Auto-run the golden-vector self check on first login.
# shellcheck shell=sh
# Installed by scripts/inject_rootfs.sh to /etc/profile.d/act_golden.sh.
#
# NOTE: keep this file pure ASCII. StarryOS boots busybox ash with
# init=/bin/sh and no LANG set; multi-byte UTF-8 in comments is
# misparsed as a backquote and aborts the script with
# "Syntax error: EOF in backquote substitution".
#
# Backend is written by inject_rootfs.sh at install time (default rknn).
ACT_BACKEND=@ACT_BACKEND@
ACT_DIR="${ACT_DIR:-/opt/act}"
if [ -x "$ACT_DIR/run_guest.sh" ] && [ ! -e /tmp/.act_golden_done ]; then
    : > /tmp/.act_golden_done
    "$ACT_DIR/run_guest.sh" "$ACT_BACKEND" 2>&1 | tee /tmp/act_golden.log
fi
