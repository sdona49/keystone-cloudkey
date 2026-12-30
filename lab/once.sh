# On the Cloud Key: everything at the same time. Speech, two descriptions, and Keystone's own search, face and plate models.
cd /srv/keystone/root/srv/fast; t0=$(date +%s); low=9999; hot=0
( while sleep 1; do awk -v t=$(cat /sys/class/thermal/thermal_zone0/temp) '/^MemFree|^Buffers|^Cached/{s+=$2}END{print int(s/1024), t}' /proc/meminfo; done > once.mem ) & W=$!
speak() { curl -s -m 100 -o /dev/null -w "$1 %{time_total} s\n" -F file=@$1.wav http://127.0.0.1:8099/v1/audio/transcriptions; }
tell() { curl -s -m 100 -o /dev/null -H "Content-Type: application/json" -d @$1.json -w "$1 %{time_total} s\n" http://127.0.0.1:8099/v1/chat/completions; }
speak t24 & A=$!; sleep 3; tell p1 & P=$!; (sleep 10; tell p2; speak t24) & Q=$!
cp /run/kslimit/src/tools/benchmark.py /srv/keystone/root/tmp/bm.py; chmod 644 /srv/keystone/root/tmp/bm.py; /srv/keystone/bin/run.sh python /tmp/bm.py; rm /srv/keystone/root/tmp/bm.py
wait $A $P $Q; kill $W; sort -n once.mem | head -1 | awk '{print "least memory left: " $1 " MB"}'; sort -k2n once.mem | tail -1 | awk '{print "hottest: " $2/1000 " C"}'; echo "all $(( $(date +%s) - t0 )) s"; echo ALLDONE
