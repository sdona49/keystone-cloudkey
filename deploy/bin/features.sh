#!/bin/bash
# Three extras that are off until you turn them on. Each one downloads what it needs, restarts Keystone, and puts the old
# settings back if Keystone does not reconnect.
#   features.sh                         what is on
#   features.sh speech on|off           speech-to-text (English)
#   features.sh speech best             adds a large model for as much of a clip as time allows, 700 MB while in use
#   features.sh speech small            the least accurate model, and the smallest
#   features.sh descriptions on|off     one written sentence per event
#   features.sh cameras on|off          person, vehicle and animal detection for third-party cameras (a virtual AI Port)
set -uo pipefail; export LC_ALL=C
B=/srv/keystone; R=$B/root; C=$R/etc/keystone/config.yaml; A=$R/opt/local-ai; M=$R/var/lib/keystone/models; D=$B/features-dl
PORT_SRC=${PORT_SRC:-https://github.com/sdona49/keystone-cloudkey/archive/refs/heads/main.tar.gz}
die() { echo "ERROR: $*" >&2; exit 1; }
metric() { curl -fsS -m 5 http://127.0.0.1:8088/metrics 2>/dev/null | awk -v k="$1" '$1==k{print int($2)}'; }

get() { # SHA256 FILE URL
  echo "$1  $2" | sha256sum -c --status 2>/dev/null && return 0
  mkdir -p "$(dirname "$2")"; echo "downloading $(basename "$2")"
  curl -fsSL --retry 3 --connect-timeout 20 --max-time 3000 -o "$2.part" "$3" && echo "$1  $2.part" | sha256sum -c --status && mv "$2.part" "$2" && return 0
  rm -f "$2.part"; die "could not download $(basename "$2"); nothing was changed"
}
lists() { # the port's own files: checksums, model graphs and recipes
  [ -s $D/src/install/extras.txt ] && return
  rm -rf $D/src; mkdir -p $D/src
  if [ -d "$PORT_SRC" ]; then cp -r "$PORT_SRC/install" "$PORT_SRC/deploy" $D/src/
  else curl -fsSL -m 120 "$PORT_SRC" | tar -xz -C $D/src --strip-components=1; fi
  [ -s $D/src/install/extras.txt ] || die "could not download the port's file list; nothing was changed"
}
fetch() { # GROUP: everything extras.txt lists for it, into $D
  local g sha path url
  while read -r g sha path url; do [ "$g" != "$1" ] || get $sha $D/$path $url; done < $D/src/install/extras.txt
}
rebuild() { # RECIPE SOURCE OUT: runs in the Debian 13 folder as an unprivileged user that can only write to /srv/build
  local w=$R/srv/build; rm -rf $w; install -d -o 10003 -g 10003 -m 700 $w
  { cp $D/src/deploy/rebuild.py $1 $w/ && { ln $2 $w/source 2>/dev/null || cp $2 $w/source; }; } || die "no space"
  chmod 644 $w/*; echo "converting $(basename $3) for this CPU"
  chroot --userspec=10003:10003 --groups=10003 $R /usr/bin/env -i PATH=/usr/bin LC_ALL=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 \
    LD_LIBRARY_PATH=/usr/lib/arm-linux-gnueabihf/openblas-pthread:/usr/lib/arm-linux-gnueabihf/blas:/usr/lib/arm-linux-gnueabihf/lapack \
    /usr/bin/python3 /srv/build/rebuild.py /srv/build/$(basename $1) /srv/build/source /srv/build/out || { rm -rf $w; die "could not convert $(basename $3)"; }
  mkdir -p "$(dirname $3)"; install -m 644 $w/out $3; rm -rf $w
}
section() { # NAME, new text on stdin: replaces one top-level section of config.yaml
  python3 -c '
import re, sys
path, name, new = sys.argv[1], sys.argv[2], sys.stdin.read()
old = open(path, encoding="utf-8").read()
text, n = re.subn(r"(?m)^%s:.*\n(?:[ \t#].*\n|\n)*" % re.escape(name), lambda m: new, old)
if n != 1: sys.exit("%s: found %d sections called %s" % (path, n, name))
open(path, "w", encoding="utf-8").write(text)' $C $1
}
is_on() { python3 -c '
import re, sys
m = re.search(r"(?m)^%s:.*\n((?:[ \t#].*\n|\n)*)" % sys.argv[2], open(sys.argv[1], encoding="utf-8").read())
s = m.group(1) if m else ""
sys.exit(0 if re.search(r"(?m)^  enabled: true", s) or re.search(r"(?m)^  provider: openai-compatible", s) else 1)' $C $1; }
server() { # the local speech and description server runs while either one is on
  if is_on stt || is_on vision; then
    systemctl enable keystone-local-ai >/dev/null 2>&1; systemctl restart keystone-local-ai
    local _; for _ in $(seq 30); do curl -fsS -m 2 http://127.0.0.1:8099/health >/dev/null 2>&1 && return 0; sleep 1; done; return 1
  else systemctl disable --now keystone-local-ai >/dev/null 2>&1; :; fi
}
ai_port() { if is_on aiport; then systemctl enable keystone-ai-port >/dev/null 2>&1; systemctl restart keystone-ai-port; else systemctl disable --now keystone-ai-port >/dev/null 2>&1; :; fi; }
healthy() { # connected to Protect, as it was before
  local _; sleep 20
  for _ in $(seq 34); do
    if [ "$adopted" = 1 ]; then [ "$(metric keystone_controller_connected)" = 1 ] && return 0; else [ -n "$(metric keystone_adopted)" ] && return 0; fi
    sleep 5
  done; return 1
}
apply() { # restart with the new settings, or go back
  echo "restarting Keystone"
  server && ai_port && systemctl restart keystone && healthy && { echo "$1"; return 0; }
  cp -p $C.prev $C; server; ai_port; systemctl restart keystone; healthy
  die "Keystone did not reconnect, so the old settings are back. See: journalctl -u keystone -u keystone-local-ai"
}

off_stt='stt:\n  enabled: false\n'
off_vision='vision:\n  provider: disabled\n  max_frames: 1               # captions are off; each extra frame costs 3-7 s of video decoding\n'
off_aiport='aiport:\n  enabled: false\n'

case "${1:-status} ${2:-}" in
"status "*)
  for f in "stt speech" "vision descriptions" "aiport cameras"; do set -- $f; is_on $1 && echo "$2: on" || echo "$2: off"; done; exit ;;
"speech on"|"speech best"|"speech small"|"descriptions on"|"cameras on"|"speech off"|"descriptions off"|"cameras off") ;;
*) sed -n 2,9p "$0" | cut -c3-; exit 1 ;;
esac
[ "$(id -u)" = 0 ] || die "run this as root"
exec 9> /run/keystone-update.lock; flock -n 9 || die "an update is running; try again later"
adopted=$(metric keystone_adopted)
cp -p $C $C.prev

case "$1 $2" in
"speech on"|"speech best"|"speech small")
  [ "$(df --output=avail -m /srv | tail -1)" -gt $([ $2 = best ] && echo 2200 || echo 700) ] || die "needs $([ $2 = best ] && echo 2.2 GB || echo 700 MB) free on /srv"
  lists; fetch speech; n=$A/models/speech.new; e=$D/src/install/extras
  case $2 in small) fetch speech-small;; best) fetch speech-on; fetch speech-best;; *) fetch speech-on;; esac
  rm -rf $n; mkdir -p $A/site $n
  for w in $D/speech/*.whl; do python3 -m zipfile -e $w $A/site || die "could not unpack $w"; done
  for t in $D/speech/*.tar.bz2; do tar -xjf $t -C $D/speech || die "could not unpack the speech model"; done
  if [ $2 = small ]; then
    install -m 644 $D/speech/sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27/{encoder_model.ort,decoder_model_merged.ort,tokens.txt,LICENSE} $n/
  else
    m=$D/speech/sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000-int8
    rebuild $e/speech/enc.json $m/model.int8.onnx $n/enc.bin; install -m 644 $m/tokens.txt $e/speech/enc.onnx $e/ck_ops.so $n/
  fi || die "the speech model is incomplete"
  if [ $2 = best ]; then
    rebuild $e/speech-large/enc.json $D/speech/large/encoder.int8.onnx $n/large/enc.bin
    install -m 644 $D/speech/large/{decoder.int8.onnx,joiner.int8.onnx,tokens.txt} $e/speech-large/enc.onnx $e/ck_ops.so $n/large/ || die "the large speech model is incomplete"
  fi
  install -m 644 $D/speech/silero_vad.onnx $n/ || die "the speech model is incomplete"
  rm -rf $A/models/speech && mv $n $A/models/speech || die "could not install the speech model"
  chmod -R u=rwX,go=rX $A
  printf 'stt:\n  enabled: true\n  backend: openai             # the small server in bin/local_ai.py, on this device\n  base_url: http://127.0.0.1:8099/v1\n  model: local\n  language: en\n  max_audio_seconds: 60\n  after_captions: true        # one at a time: together they came close to the 120 s that Protect allows\n' | section stt || die "could not change the settings"
  rm -rf $D; apply "Speech-to-text is on. Now turn on speech for your cameras in Protect, under Settings > Intelligence." ;;
"descriptions on")
  [ "$(df --output=avail -m /srv | tail -1)" -gt 1500 ] || die "needs 1.5 GB free on /srv while it converts the model"
  lists; fetch detector; fetch descriptions
  n=$A/models/describe.new; e=$D/src/install/extras; rm -rf $n; mkdir -p $n
  for g in look say; do rebuild $e/describe/$g.json $D/descriptions/pytorch_model.bin $n/$g.bin; done
  install -m 644 $e/describe/{look,say}.onnx $e/ck_ops.so $D/detector/yolox_nano.onnx $D/descriptions/vocab.txt $n/ || die "could not install the model"
  rm -rf $A/models/describe && mv $n $A/models/describe || die "could not install the model"
  chmod -R u=rwX,go=rX $A
  printf 'vision:\n  provider: openai-compatible # the small server in bin/local_ai.py, on this device\n  base_url: http://127.0.0.1:8099/v1\n  model: git-base-coco\n  max_frames: 1               # each extra frame costs 3-7 s of video decoding\n  cross_camera_context_seconds: 0\n  detector_boxes: true        # look where Protect saw someone\n' | section vision || die "could not change the settings"
  rm -rf $D; apply "Written descriptions are on. Each event now gets one sentence, about 10 seconds after its search and faces." ;;
"cameras on")
  grep -q AI_PORT_RESTART_S $R/opt/keystone/keystone/app.py || die "this Keystone is too old for it. Run: systemctl start keystone-update"
  lists; fetch detector
  mkdir -p $M/yolox; cp $D/detector/yolox_nano.onnx $D/src/install/extras/yolox/yolox_nano.ncnn.param $M/yolox/ || die "no space"
  rebuild $D/src/install/extras/yolox/yolox_nano.json $D/detector/yolox_nano.onnx $M/yolox/yolox_nano.ncnn.bin
  chown -R 10001:10001 $M/yolox
  # Protect only talks to an AI Port on TCP 443, which the Cloud Key's own web page holds, so keystone-ai-port passes 443 on to 8443.
  printf 'aiport:\n  enabled: true\n  mgmt_port: 8443             # keystone-ai-port.service passes port 443 on to it\n  detector_variant: yolox_nano\n  detector_auto_download: false\n  detector_threads: 4\n  detect_fps: 1\n  analyze_keyframes_only: true\n  analyze_max_width: 640\n  snapshot_max_width: 0       # thumbnails from the 640-pixel picture\n  audio_vad_enabled: false\n  audio_alarms_enabled: false\n  package_enabled: false\n' | section aiport || die "could not change the settings"
  rm -rf $D; apply "Camera detection is on. Adopt the new AI Port in Protect > UniFi Devices, then pair one camera with it. Port 443 here now belongs to it; use 'features.sh cameras off' to get the Cloud Key's own page back." ;;
"speech off") printf "$off_stt" | section stt || die "could not change the settings"; apply "Speech-to-text is off."; rm -rf $A/models/speech $A/site ;;
"descriptions off") printf "$off_vision" | section vision || die "could not change the settings"; apply "Written descriptions are off."; rm -rf $A/models/describe ;;
"cameras off") printf "$off_aiport" | section aiport || die "could not change the settings"; apply "Camera detection is off. Remove the AI Port in Protect if you adopted it."; rm -rf $M/yolox ;;
esac
