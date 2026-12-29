#!/bin/bash
# Benchmark an installed Cloud Key, as root, from a copy of this repository:  bash tools/benchmark.sh
# Takes about 4 minutes. Keystone keeps running, but its answers are slower meanwhile. It changes nothing: the search test
# uses a temporary table that PostgreSQL drops at the end.
set -euo pipefail
B=/srv/keystone; R=$B/root; F=/sys/devices/system/cpu/cpu0/cpufreq; T=/sys/class/thermal/thermal_zone0/temp
[ "$(id -u)" = 0 ] && [ -x $B/bin/run.sh ] || { echo "run this as root on a Cloud Key with Keystone installed"; exit 1; }
here=$(cd "$(dirname "$0")" && pwd); mkdir -p $R/tmp; py=$(mktemp $R/tmp/benchmark.XXXXXX); trap 'rm -f "$py"' EXIT
state() { echo "CPU $(( $(cat $F/scaling_cur_freq) / 1000 )) MHz, $(( $(cat $T) / 1000 )) C, $(awk '/^MemFree|^Buffers|^Cached/{s+=$2}END{print int(s/1024)}' /proc/meminfo) MB memory free"; }
metric() { curl -fsS -m 5 http://127.0.0.1:8088/metrics | awk -v k="$1" 'index($1,k)==1 && !n++{print $2}'; }

echo "$(date +%F), Keystone $(curl -fsS -m 5 http://127.0.0.1:8088/metrics | sed -n 's/^keystone_build_info{version="\(.*\)"}.*/\1/p')"
echo "Before: $(state)"; echo
cat "$here/benchmark.py" > "$py"; chmod 644 "$py"
$B/bin/run.sh python "/tmp/$(basename "$py")"
echo
echo "Search over 20,000 stored vectors, exact scan, no index:"
chroot --userspec=5432:5432 --groups=5432 $R /usr/bin/env -i PATH=/usr/bin LC_ALL=C.UTF-8 HOME=/tmp /usr/lib/postgresql/17/bin/psql \
  -X -q -At -h /run/postgresql -U postgres -d unifi-protect -v ON_ERROR_STOP=1 <<'S' | sed -n 's/^Time: \([0-9.]*\) ms.*/\1/p' | sort -n | awk '{t[NR]=$1}END{printf "%.0f ms\n", t[int((NR+1)/2)]}'
set statement_timeout='120s'; set jit=off;
create temp table bench(id serial, v vector(768));
insert into bench(v) select (select array_agg(x)::vector(768) from (select random()-0.5+0*i as x from generate_series(1,768)) s) from generate_series(1,20000) i;
create temp table q as select v from bench where id=777;
select count(*) from (select id from bench order by v <=> (select v from q) limit 50) s;
\timing on
select count(*) from (select id from bench order by v <=> (select v from q) limit 50) s;
select count(*) from (select id from bench order by v <=> (select v from q) limit 50) s;
select count(*) from (select id from bench order by v <=> (select v from q) limit 50) s;
S
echo
n=$(metric keystone_caption_duration_seconds_count); s=$(metric keystone_caption_duration_seconds_sum)
awk -v n="${n:-0}" -v s="${s:-0}" 'BEGIN{ if (n>0) printf "Real camera events since Keystone started: %d, %.1f s each on average\n", n, s/n; else print "No camera events since Keystone started" }'
echo "Keystone uses $(( $(cat /sys/fs/cgroup/memory/system.slice/keystone.service/memory.usage_in_bytes) / 1048576 )) MB, PostgreSQL $(( $(cat /sys/fs/cgroup/memory/system.slice/keystone-postgres.service/memory.usage_in_bytes) / 1048576 )) MB"
echo "After: $(state)"
