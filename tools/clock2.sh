#!/bin/bash
# On the Cloud Key: realistic (one busy event per minute) and sustained load at raised clocks.
# Runtime-only: nothing is written to /etc, and a reboot restores Ubiquiti's 747.5 MHz cap.
W=/tmp/ckclk; F=/sys/devices/system/cpu/cpu0/cpufreq; T=/sys/class/thermal
LIMIT=95000; cd $W || exit 1
setclk() { if [ "$1" -gt 747500 ]; then echo "$1" > $F/scaling_max_freq; echo "$1" > $F/scaling_setspeed
  else echo "$1" > $F/scaling_setspeed; echo 747500 > $F/scaling_max_freq; fi; }
finish() { pkill -x nbench; setclk 747500; kill $G 2>/dev/null; systemctl start unifi
  echo "restored: clock=$(cat $F/scaling_cur_freq) max=$(cat $F/scaling_max_freq) unifi=$(systemctl is-active unifi)"; echo FINISHED; }
trap finish EXIT; trap 'exit 1' INT TERM HUP
rm -f abort temps.log err.log; MAIN=$$
( while sleep 1; do
    hot=0; line=""
    for z in 0 1 2; do t=$(cat $T/thermal_zone$z/temp 2>/dev/null); case "$t" in ''|*[!0-9]*) t=999999;; esac
      line="$line $t"; [ "$t" -gt $hot ] && hot=$t; done
    echo "$(date +%s) $(cat $F/scaling_cur_freq)$line" >> temps.log
    if [ $hot -ge $LIMIT ]; then setclk 598000; echo "$line" > abort; pkill -x nbench; fi
    kill -0 $MAIN 2>/dev/null || { setclk 747500; pkill -x nbench; exit; }
  done ) & G=$!
systemctl stop unifi; sleep 5; sync
run() { ./nbench $1.param $1.bin 3 $2 $2 4 $3 fp32 $1.in out.$1. 2>>err.log; }
check() { s=$(cat out.v192.0 out.plate.0 | md5sum | cut -c1-12); [ -z "$REF" ] && REF=$s; [ "$s" = "$REF" ] || { bad=$((bad+1)); echo "WRONG OUTPUT"; }; }
step() { # name clock seconds period(0 = non-stop)
  [ -e abort ] && return
  setclk $2; start=$(date +%s); n=0; bad=0; busy=0
  while [ $(( $(date +%s) - start )) -lt $3 ] && [ ! -e abort ]; do
    b0=$(date +%s); rm -f out.*; run v192 192 12 >/dev/null; run plate 416 5 >/dev/null; [ -e abort ] && break
    check; n=$((n+1)); b1=$(( $(date +%s) - b0 )); busy=$((busy+b1))
    if [ $4 -gt 0 ]; then setclk 747500; [ $b1 -lt $4 ] && sleep $(( $4 - b1 )); [ -e abort ] || setclk $2; fi
  done
  echo "== $1 @ $2: rounds=$n busy_s_per_round=$(( n ? busy/n : 0 )) wrong=$bad"
  awk -v s=$start '$1>=s{k++; c[k]=$3/1000; if($3>a)a=$3; if($4>b)b=$4; if($5>d)d=$5}
    END{h=int(k/2); for(i=1;i<=k;i++){ if(c[i]>p[i>h])p[i>h]=c[i] }
    printf "   max CPU %.1f, power chip %.1f, third sensor %.1f | CPU peak first half %.1f, second half %.1f\n",a/1000,b/1000,d/1000,p[0],p[1]}' temps.log
}
step "stock, one event a minute" 747500 420 60
step "one event a minute" 1040000 600 60
step "one event a minute" 1196000 600 60
step "non-stop" 1040000 900 0
[ -e abort ] && echo "STOPPED by the 95 C guard:$(cat abort)"
echo "kernel_errors=$(dmesg | grep -ciE 'oops|BUG:|segfault|mmc.*error|I/O error')"
