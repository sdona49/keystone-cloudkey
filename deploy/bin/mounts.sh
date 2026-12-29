#!/bin/sh
# Prepare or release the private mounts inside the Debian 13 folder.
R=/srv/keystone/root
is() { grep -q " $1 " /proc/mounts; }
case "$1" in
up)
  is $R/proc    || mount -t proc -o nosuid,nodev,noexec proc $R/proc || exit 1
  is $R/dev/shm || mount -t tmpfs -o nosuid,nodev,size=128m tmpfs $R/dev/shm || exit 1
  is $R/tmp     || mount -t tmpfs -o nosuid,nodev,size=384m,mode=1777 tmpfs $R/tmp || exit 1
  ;;
down)
  for m in $R/tmp $R/dev/shm $R/proc; do is $m && umount $m; done; :
  ;;
esac
