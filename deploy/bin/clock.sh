#!/bin/sh
# Run the CPU at 1.04 GHz, but drop to Ubiquiti's 747.5 MHz at 85 C until it cools to 75 C.
# This firmware does not throttle by itself, so do not raise the clock without this guard.
F=/sys/devices/system/cpu/cpu0/cpufreq; T=${CLOCK_TEMP_FILE:-/sys/class/thermal/thermal_zone0/temp}
slow() { echo 747500 > $F/scaling_setspeed; echo 747500 > $F/scaling_max_freq; }
fast() { echo 1040000 > $F/scaling_max_freq; echo 1040000 > $F/scaling_setspeed; }
slow; [ "$1" = stop ] && exit 0
trap 'slow; exit 0' TERM INT HUP
state=slow
while :; do
  t=$(cat "$T" 2>/dev/null); case "$t" in ''|*[!0-9]*) t=999999;; esac   # unreadable sensor counts as hot
  if [ $state = fast ] && [ "$t" -ge 85000 ]; then slow; state=slow; echo "CPU $t: slowed to 747.5 MHz"
  elif [ $state = slow ] && [ "$t" -le 75000 ]; then fast; state=fast; echo "CPU $t: running at 1.04 GHz"; fi
  sleep 2
done
