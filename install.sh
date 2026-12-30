#!/bin/bash
# Turn a UniFi Cloud Key Gen1 (UC-CK) into a virtual AI Key for UniFi Protect, using Keystone. Unofficial.
# Run on the Cloud Key as root:   curl -fsSL https://raw.githubusercontent.com/sdona49/keystone-cloudkey/main/install.sh | bash
# Safe to run again: finished downloads are kept, and UniFi Network is only switched off once everything else is ready.
set -euo pipefail
export LC_ALL=C

REPO=${KEYSTONE_REPO:-https://github.com/sdona49/keystone-cloudkey}
SRC=${KEYSTONE_SRC:-$REPO/archive/refs/heads/main.tar.gz}
BIN=${KEYSTONE_BIN:-$REPO/releases/download/binaries-1}
B=${KEYSTONE_BUILD_ONLY:-/srv/keystone}   # testing: build into another directory and stop before touching the system
R=$B/root; DL=$B/dl; S=/var/lib/keystone-update/src

say() { printf '\n== %s\n' "$*" || true; }  # a lost terminal must not stop the switch-over
die() { printf '\nERROR: %s\n' "$*" >&2 || true; exit 1; }

# get SHA256 FILE URL...   tries each URL, keeps only a file with the right checksum
get() {
  local sha=$1 out=$2 url; shift 2
  [ -f "$out" ] && echo "$sha  $out" | sha256sum -c --status && return 0
  for url in "$@" "$@"; do
    curl -fsSL --connect-timeout 20 --max-time 1800 -o "$out.part" "$url" 2>/dev/null || continue
    echo "$sha  $out.part" | sha256sum -c --status && { mv "$out.part" "$out"; return 0; }
  done
  rm -f "$out.part"; echo "could not download $(basename "$out")" >&2; return 1
}
export -f get
in_root() { local id=$1; shift; chroot --userspec=$id:$id --groups=$id $R /usr/bin/env -i PATH=/usr/bin:/usr/sbin LC_ALL=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 \
  GIT_SSL_CAINFO=/etc/ssl/certs/ca-certificates.crt GIT_TERMINAL_PROMPT=0 "$@"; }

check() {
  [ "$(id -u)" = 0 ] || die "run this as root"
  [ "$(uname -m)" = armv7l ] && [[ "$(ubnt-tools id 2>/dev/null)" == *board.sysid=0xe940* ]] ||
    die "this only supports the UniFi Cloud Key Gen1 (UC-CK). Gen2 and other models are different hardware."
  grep -q '^UCK\.mtk7623\.v1\.1\.' /usr/lib/version || die "update the Cloud Key to its latest firmware (1.1.x) first"
  mountpoint -q /srv || die "/srv is not mounted"
  [ -n "${KEYSTONE_BUILD_ONLY:-}" ] || [ ! -e $B ] || [ -e $B/.installing ] || die "Keystone is already installed in $B"
  [ "$(df --output=avail -m /srv | tail -1)" -ge 3000 ] || die "needs 3 GB free on /srv"
  [ "$(date +%Y)" -ge 2026 ] || die "the clock is wrong ($(date)); fix the network or time server first"
}

confirm() {
  cat <<E

This installs Keystone, an unofficial virtual AI Key for UniFi Protect, on this Cloud Key.

  * UniFi Network on this Cloud Key will be switched OFF. If it manages your network, move it to another
    controller first. Its data stays on the device.
  * The reset button will reset Keystone like an AI Key instead of erasing the Cloud Key.
  * Search, faces and licence plates work. Speech-to-text, descriptions and third-party cameras are optional extras,
    off until you run /srv/keystone/bin/features.sh.
  * It keeps itself up to date from GitHub: Keystone from its own project, this port's changes and scripts from
    $REPO. Those scripts run as root.
  * Two of the downloaded models are licensed for NON-COMMERCIAL RESEARCH ONLY:
      MobileCLIP2 (search):  https://github.com/apple/ml-mobileclip/blob/main/LICENSE_MODELS
      InsightFace (faces):   https://github.com/deepinsight/insightface#license
    You are responsible for complying with both.
  * Not made, supported or endorsed by Ubiquiti. It may void support for this device.

It downloads about 450 MB. Allow 10 to 30 minutes, depending on your internet connection.
E
  [ "${KEYSTONE_ACCEPT:-}" = yes ] && return
  local a; read -r -p 'Type "yes" to accept and install: ' a < /dev/tty || die "no terminal to ask on"
  [ "$a" = yes ] || die "nothing was changed"
}

system() {
  say "Downloading Debian 13 (365 packages, 222 MB)"
  mkdir -p $DL/debs $DL/wheels $R
  sed 's/#.*//' $DL/src/install/debs.txt | xargs -P 4 -L 1 bash -c 'get "$0" "'$DL'/debs/$(basename "$1")" \
    "http://deb.debian.org/debian/$1" "https://snapshot.debian.org/archive/debian/20261227T000000Z/$1"' ||
    die "some packages could not be downloaded; run the installer again to continue"
  say "Unpacking"
  # base-files comes first because it holds the /bin, /lib and /sbin links
  local sha path
  while read -r sha path; do
    dpkg-deb --fsys-tarfile "$DL/debs/$(basename "$path")" | tar -x -C $R --keep-directory-symlink \
      --exclude='./usr/share/doc/*' --exclude='./usr/share/man/*' --exclude='./usr/share/locale/*' --exclude='./usr/share/info/*'
  done < $DL/src/install/debs.txt
  while read -r sha path; do
    get $sha "$DL/wheels/$(basename "$path")" "$path" || die "run the installer again to continue"
    python3 -m zipfile -e "$DL/wheels/$(basename "$path")" $R/usr/local/lib/python3.13/dist-packages
  done < $DL/src/install/wheels.txt

  cp $R/usr/share/base-passwd/passwd.master $R/etc/passwd; cp $R/usr/share/base-passwd/group.master $R/etc/group
  cat >> $R/etc/passwd <<'E'
postgres:x:5432:5432::/var/lib/postgresql:/bin/sh
keystone:x:10001:10001::/var/lib/keystone:/usr/sbin/nologin
keystone-update:x:10002:10002::/var/lib/keystone-update:/usr/sbin/nologin
E
  printf 'postgres:x:5432:\nkeystone:x:10001:\nkeystone-update:x:10002:\n' >> $R/etc/group
  echo '127.0.0.1 localhost' > $R/etc/hosts; cp -L /etc/resolv.conf $R/etc/resolv.conf; cp /etc/timezone $R/etc/timezone
  mkdir -p $R/dev/shm $R/etc/ssl/certs $R/etc/keystone $R/opt/keystone $R/tmp
  local n; for n in "null 3" "zero 5" "full 7" "random 8" "urandom 9"; do set -- $n; [ -e $R/dev/$1 ] || mknod -m 666 $R/dev/$1 c 1 $2; done
  ln -sfn /proc/self/fd $R/dev/fd; ln -sfn /proc/self/fd/1 $R/dev/stdout; ln -sfn /proc/self/fd/2 $R/dev/stderr
  # onnxruntime aborts without a CPU description. A static copy avoids exposing the real /sys to Keystone.
  local c=$R/sys/devices/system/cpu i; mkdir -p $c
  for i in online possible present; do echo 0-3 > $c/$i; done; echo 3 > $c/kernel_max
  for i in 0 1 2 3; do
    mkdir -p $c/cpu$i/topology $c/cpu$i/cpufreq
    echo 598000 > $c/cpu$i/cpufreq/cpuinfo_min_freq; echo 1300000 > $c/cpu$i/cpufreq/cpuinfo_max_freq
    echo $i > $c/cpu$i/topology/core_id; echo 0 > $c/cpu$i/topology/physical_package_id
    echo f > $c/cpu$i/topology/core_siblings; echo 0-3 > $c/cpu$i/topology/core_siblings_list
    printf '%x\n' $((1 << i)) > $c/cpu$i/topology/thread_siblings; echo $i > $c/cpu$i/topology/thread_siblings_list
  done
  find $R/usr/share/ca-certificates -name '*.crt' | sort | xargs cat > $R/etc/ssl/certs/ca-certificates.crt
  local l=/usr/lib/arm-linux-gnueabihf
  printf '%s\n' $l/openblas-pthread $l/blas $l/lapack > $R/etc/ld.so.conf.d/00-keystone.conf
  chroot $R /usr/sbin/ldconfig
  install -d -o 5432 -g 5432 $R/run/postgresql $R/var/lib/postgresql
  install -d -o 10001 -g 10001 -m 700 $R/var/lib/keystone
  install -d -o 10002 -g 10002 -m 700 $R/var/lib/keystone-update $R/var/lib/keystone-update/tmp
}

programs() {
  say "Installing ffmpeg, ncnn and pgvector"
  local sha name; mkdir -p $DL/bin
  while read -r sha name; do get $sha $DL/bin/$name $BIN/$name || die "run the installer again to continue"; done < $DL/src/install/binaries.txt
  install -m 755 $DL/bin/ffmpeg-armv7 $R/opt/ffmpeg; install -m 755 $DL/bin/libncnn-armv7.so $R/opt/libncnn.so
  tar -xzf $DL/bin/pgvector-armv7-pg17.tar.gz -C $R/usr/share/postgresql/17 extension
  tar -xzf $DL/bin/pgvector-armv7-pg17.tar.gz -C $R/usr/lib/postgresql/17 lib

  say "Installing Keystone"
  local W=/var/lib/keystone-update
  rm -rf $R$S
  in_root 10002 HOME=$W git clone -q -b cloudkey ${KEYSTONE_GIT:-$REPO} $S || die "could not download Keystone; run the installer again"
  # Updates come straight from the Keystone project; our changes are replayed on top.
  in_root 10002 HOME=$W git -C $S remote set-url origin https://github.com/seeARMS/keystone
  in_root 10002 HOME=$W git -C $S remote add port $REPO
  in_root 10002 HOME=$W git -C $S config user.name "Cloud Key updater"
  in_root 10002 HOME=$W git -C $S config user.email updater@localhost
  in_root 10002 HOME=$W git -C $S fetch -q --prune --tags --force origin
  rm -rf $R/opt/keystone/*
  cp -r $R$S/src/keystone $R$S/packages/keystone-perception/src/keystone_perception $R$S/LICENSE $R$S/NOTICE $R$S/docker/init-protect-db.sql $R/opt/keystone/
  chown -R 0:0 $R/opt/keystone; chmod -R u=rwX,go=rX $R/opt/keystone
}

models() {
  say "Downloading models (170 MB) from their original sources"
  local M=$R/var/lib/keystone/models sha path url
  mkdir -p $M/face/buffalo_m $M/lpr $M/mobileclip2-s0
  while read -r sha path url; do
    case $url in
    *.zip)
      echo "$sha  $M/$path" | sha256sum -c --status 2>/dev/null && continue
      [ -s $DL/faces.zip ] || { curl -fsSL -o $DL/faces.zip.part "$url" && mv $DL/faces.zip.part $DL/faces.zip; } || die "run the installer again to continue"
      python3 - $DL/faces.zip $M/$path <<'E'
import sys, zipfile
z = zipfile.ZipFile(sys.argv[1])
open(sys.argv[2], "wb").write(z.read(next(n for n in z.namelist() if n.endswith(sys.argv[2].rsplit("/", 1)[1]))))
E
      echo "$sha  $M/$path" | sha256sum -c --status || { rm -f $DL/faces.zip; die "damaged download of $path; run the installer again"; } ;;
    *) get $sha $M/$path "$url" || die "run the installer again to continue" ;;
    esac
  done < $DL/src/install/models.txt
  say "Converting models for this CPU"
  cp $DL/src/deploy/rebuild.py $M/; cp -r $DL/src/install/models/. $M/; chown -R 10001:10001 $M
  local m; for m in face/buffalo_m/det_2.5g face/w600k_mbf lpr/plate_yolox_tiny_640 mobileclip2-s0/vision_model; do
    in_root 10001 python3 /var/lib/keystone/models/rebuild.py /var/lib/keystone/models/$m.json /var/lib/keystone/models/$m.onnx \
      /var/lib/keystone/models/$m.ncnn.bin || die "could not convert $m"
    rm $M/$m.json
  done
  rm $M/rebuild.py
}

files() {
  mkdir -p $B/bin $B/units
  cp $DL/src/deploy/bin/* $DL/src/deploy/setup-pg.sh $B/bin/; chmod 755 $B/bin/*
  cp $DL/src/deploy/units/* $B/units/; cp $DL/src/deploy/known-test-failures $B/
  install -m 640 -g 10001 $DL/src/deploy/config.yaml $R/etc/keystone/config.yaml
  # Come back as the same device after an uninstall: Protect 7.4.119 dropped every connection from a new MAC.
  local mac s=$R/var/lib/keystone/device-state.json; mac=$(cat /srv/keystone-mac 2>/dev/null || true)
  if [[ "$mac" =~ ^[0-9A-F]{12}$ ]] && [ ! -e $s ]; then
    printf '{"mac": "%s"}\n' "$mac" > $s; chown 10001:10001 $s; chmod 600 $s
  fi
}

undo() {
  trap - EXIT; say "Something went wrong; switching UniFi Network back on"
  systemctl disable --now keystone-update.timer keystone-update-version.timer keystone-button keystone keystone-postgres keystone-clock \
    keystone-update-recover >/dev/null 2>&1 || true
  systemctl stop keystone-mounts >/dev/null 2>&1 || true
  (cd /run && ubnt-systool resetbutton true) || true
  rm -rf $R/var/lib/postgresql/17   # half-made database; a retry starts clean
  systemctl unmask unifi >/dev/null 2>&1 || true; systemctl start unifi || true
  die "not installed. See: journalctl -u keystone -u keystone-postgres. Run the installer again to retry."
}

switch_over() {
  say "Switching UniFi Network off and Keystone on"
  trap undo EXIT; trap '' HUP PIPE; trap 'exit 1' INT TERM
  systemctl stop unifi; systemctl mask unifi >/dev/null 2>&1
  cp $B/units/* /etc/systemd/system/; systemctl daemon-reload
  systemctl restart keystone-mounts   # restart: an earlier install may have left it marked as running
  $B/bin/setup-pg.sh
  # Ubiquiti's own button handler must be off before ours is on: its reset would erase Keystone.
  (cd /run && ubnt-systool resetbutton false); [ "$(ubnt-systool resetbutton)" = disabled ]
  systemctl enable keystone-postgres keystone keystone-clock keystone-button keystone-update-recover \
    keystone-update.timer keystone-update-version.timer >/dev/null 2>&1
  systemctl start keystone-clock keystone
  local i ok=0
  for i in $(seq 60); do
    sleep 5; [[ "$(curl -fsS -m 4 http://127.0.0.1:8088/metrics 2>/dev/null)" == *keystone_adopted* ]] && { ok=1; break; }
  done
  [ $ok = 1 ] || { say "Keystone did not start"; exit 1; }
  systemctl start keystone-button keystone-update.timer keystone-update-version.timer
  trap - EXIT INT TERM
}

main() {
  check; confirm
  mkdir -p $DL; touch $B/.installing
  exec 8> $B/.lock; flock -n 8 || die "the installer is already running"
  say "Downloading the installer files"
  rm -rf $DL/src; mkdir $DL/src
  curl -fsSL "$SRC" | tar -xz -C $DL/src --strip-components=1 || die "could not download $SRC"
  system
  mountpoint -q $R/proc || mount -t proc -o nosuid,nodev,noexec proc $R/proc; trap 'umount $R/proc 2>/dev/null || true' EXIT
  programs; models; files
  umount $R/proc; trap - EXIT
  [ -z "${KEYSTONE_BUILD_ONLY:-}" ] || { say "built in $B; the system was not touched"; exit; }
  switch_over
  rm -rf $DL $B/.installing $B/.lock
  say "Done"
  echo "Open UniFi Protect > UniFi Devices, remove any old entry for this AI Key, and adopt the one at $(ip -4 route get 1.1.1.1 | sed -n 's/.* src \([0-9.]*\).*/\1/p')."
  echo "If it asks for a login, use ubnt / ubnt. Then choose your cameras under Settings > Intelligence."
  echo "It prepares its word list for about two hours after the first start; searches may be slow or incomplete until then. A restart continues where it stopped. To remove it: $B/bin/uninstall.sh --yes"
}
main "$@"
