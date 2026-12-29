#!/bin/bash
# On the Cloud Key: full Keystone against a mock Protect on loopback. UniFi restarts however this exits.
R=/srv/keystone-test/root; F=/sys/devices/system/cpu/cpu0/cpufreq
ch() { chroot $R /usr/bin/env LD_LIBRARY_PATH=/usr/lib/arm-linux-gnueabihf/openblas-pthread:/usr/lib/arm-linux-gnueabihf/blas:/usr/lib/arm-linux-gnueabihf/lapack PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/opt/keystone KEYSTONE_NCNN_LIB=/opt/libncnn.so HOME=/tmp "$@"; }
cleanup() { kill $M 2>/dev/null; [ -f $R/bench/pg/postmaster.pid ] && kill -INT $(head -1 $R/bench/pg/postmaster.pid); sleep 3; umount $R/dev/shm $R/proc; systemctl start unifi; echo "clock=$(cat $F/scaling_cur_freq) unifi=$(systemctl is-active unifi)"; echo FINISHED; }
trap cleanup EXIT
: > /srv/keystone-test/err.log; systemctl stop unifi; sleep 4; sync; echo 1000 > /proc/self/oom_score_adj
mount -t proc proc $R/proc; mkdir -p $R/dev/shm; mount -t tmpfs -o size=128m tmpfs $R/dev/shm
( while sleep 5; do echo "$(cat $F/scaling_cur_freq) $(cat /sys/class/thermal/thermal_zone0/temp) $(awk '/^MemFree|^Buffers|^Cached/{s+=$2}END{print int(s/1024)}' /proc/meminfo)"; done ) > /srv/keystone-test/mon.log & M=$!
TIMEFORMAT=%R; echo -n "lean ffmpeg, 1 frame at 4 s: "; time ch /opt/ffmpeg -nostdin -loglevel error -y -ss 4 -i /bench/ev15.mp4 -frames:v 1 -q:v 3 /tmp/a.jpg
echo -n "lean ffmpeg, decode 11 s of 1080p15: "; time ch /opt/ffmpeg -nostdin -loglevel error -y -i /bench/ev15.mp4 -an -f null -
V=$R/bench/state/models; for mode in fast search; do
cp $R/bench/v192.param $V/mobileclip2-s0/vision_model.ncnn.param; cp $R/bench/v192.bin $V/mobileclip2-s0/vision_model.ncnn.bin
[ $mode = fast ] && { cp $R/bench/f320.param $V/face/det_500m.ncnn.param; cp $R/bench/f320.bin $V/face/det_500m.ncnn.bin; }
echo "== $mode"; ch /usr/bin/env -u PYTHONDONTWRITEBYTECODE MODE=$mode timeout 420 /usr/bin/python3 /bench/e2e.py 2>>/srv/keystone-test/err.log; echo "exit=$?"; done
dmesg | grep -iE "out of memory|killed process" | tail -3
