# Auto-run the golden-vector self check on first login.
# Installed by scripts/inject_rootfs.sh to /etc/profile.d/act_golden.sh.
#
# NOTE: keep this file pure ASCII. StarryOS boots busybox ash with
# init=/bin/sh and no LANG set; multi-byte UTF-8 in comments is
# misparsed as a backquote and aborts the script with
# "Syntax error: EOF in backquote substitution".
#
# A marker under /tmp keeps it to one run per boot; delete it to rerun.
if [ -x /opt/act/run_guest.sh ] && [ ! -e /tmp/.act_golden_done ]; then
    : > /tmp/.act_golden_done
    /opt/act/run_guest.sh rknn 2>&1 | tee /tmp/act_golden.log
fi
