# On the Cloud Key: time the ncnn candidates in nc/, one after another, while the processor has nothing else to do
F=/srv/keystone/root/srv/fast; cd $F
for m in ${*:-S0_192 S0_224 S2_192 S2_224 S2_256 S3_192 S3_256 f05_320 f05_480 f05_640 f25_320 f25_480 f25_640 f10_640 r50_112 plate_416 plate_640 yn_416 yt_416 ys_640}; do s=${m##*_}; n=$m; [ -e nc/$n.ncnn.param ] || n=${m%_*}
  while [ $(cat /sys/class/thermal/thermal_zone0/temp) -gt 78000 ] || ps -eo pcpu,args | grep "[l]ocal_ai.py [sd]" | awk '$1>5{f=1}END{exit !f}' && top -b -n1 | grep -q "9[0-9]\.[0-9].*python3"; do sleep 3; done
  bash run.sh 900 /srv/fast/nc.py /srv/fast/nc/$n $s 2>&1 | grep -v "^end"; done; echo ALLDONE
