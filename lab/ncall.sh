# On the Cloud Key: time every ncnn candidate in nc/
F=/srv/keystone/root/srv/fast; cd $F
for p in nc/*.ncnn.param; do m=${p%.ncnn.param}; s=${m##*_}; case $m in *_[0-9]*) ;; nc/r50) s=112;; nc/ys) s=640;; *) s=416;; esac
  while [ $(cat /sys/class/thermal/thermal_zone0/temp) -gt 80000 ]; do sleep 3; done
  bash run.sh 700 /srv/fast/nc.py /srv/fast/$m $s 2>&1 | grep -v "^end"; done; echo ALLDONE
