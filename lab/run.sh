#!/bin/bash
# run.sh MB SCRIPT ARGS...: in the Debian 13 folder, memory-capped, stopped at 88 C; Keystone keeps priority
R=/srv/keystone/root; L=/usr/lib/arm-linux-gnueabihf; cap=$1; shift
g=/sys/fs/cgroup/memory/kslimit; mkdir -p $g; echo 0 > $g/memory.force_empty 2>/dev/null; echo $((cap<<20)) > $g/memory.limit_in_bytes
( echo $BASHPID > $g/tasks; exec nice -n 5 chroot --userspec=10003:10003 --groups=10003 $R /usr/bin/env -i PATH=/usr/bin LC_ALL=C.UTF-8 HOME=/tmp PYTHONDONTWRITEBYTECODE=1 LD_LIBRARY_PATH=$L/openblas-pthread:$L/blas:$L/lapack /usr/bin/python3 "$@" 2> >(grep --line-buffered -avE '^Schema|^$|registered' >&2) ) & p=$!
while kill -0 $p 2>/dev/null; do t=$(cat /sys/class/thermal/thermal_zone0/temp); [ $t -gt 88000 ] && { echo "too hot: $t"; kill $p; for q in $(cat $g/tasks); do kill $q; done; }; sleep 1; done
echo "end: $(cat /sys/class/thermal/thermal_zone0/temp) mC, free $(awk '/^MemFree|^Cached/{s+=$2}END{print int(s/1024)}' /proc/meminfo) MB, most in group $(( $(cat $g/memory.max_usage_in_bytes) >> 20 )) MB"; echo 0 > $g/memory.max_usage_in_bytes
