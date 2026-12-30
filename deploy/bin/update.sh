#!/bin/bash
# Keystone self-updater. Runs entirely on the Cloud Key; nothing else is involved.
#   update.sh version        report Ubiquiti's latest AI Key version, so Protect never offers an update
#   update.sh release [TAG]  install the newest release that is at least 3 days old, with the port's latest changes
#   update.sh status         what is installed and how the last run went
# Any failure leaves, or puts back, the version that was working. Log: journalctl -u 'keystone-update*'
set -uo pipefail; export LC_ALL=C
trap '' PIPE HUP  # losing the terminal must never stop a rollback
B=/srv/keystone; R=$B/root; W=/var/lib/keystone-update; S=$W/src; C=$R/etc/keystone/config.yaml
REPO=seeARMS/keystone; MIN_AGE_DAYS=${MIN_AGE_DAYS:-3}
PORT_SRC=${PORT_SRC:-https://github.com/sdona49/keystone-cloudkey/archive/refs/heads/main.tar.gz}
L=/usr/lib/arm-linux-gnueabihf; STATUS=$B/update-status
say() { echo "$*"; }
finish() { echo "$(date '+%F %T %Z') $1: $2" >> $STATUS; tail -n 50 $STATUS > $STATUS.new && mv $STATUS.new $STATUS; say "$1: $2"; [ "$1" != failed ]; exit; }

# Everything that touches downloaded code runs as an unprivileged user that cannot read Keystone's data.
up() { chroot --userspec=10002:10002 --groups=10002 $R /usr/bin/env -i PATH=$W/venv/bin:/usr/bin:/usr/sbin HOME=$W TMPDIR=$W/tmp \
  LC_ALL=C.UTF-8 GIT_SSL_CAINFO=/etc/ssl/certs/ca-certificates.crt GIT_TERMINAL_PROMPT=0 PYTHONDONTWRITEBYTECODE=1 \
  LD_LIBRARY_PATH=$L/openblas-pthread:$L/blas:$L/lapack "$@"; }
git_() { up git -C $S "$@"; }
ensure_venv() { # the tests import Keystone even in child processes that clear the environment
  local sp want="$S/src
$S/packages/keystone-perception/src"
  [ "$(cat $R$W/venv/lib/python3*/site-packages/keystone-src.pth 2>/dev/null)" = "$want" ] && return 0
  rm -rf $R$W/venv; up python3 -m venv --without-pip --system-site-packages $W/venv || return 1
  sp=$(echo $R$W/venv/lib/python3*/site-packages); [ -d "$sp" ] || return 1   # only now is there a folder to find
  echo "$want" > $sp/keystone-src.pth
}
metric() { curl -fsS -m 5 http://127.0.0.1:8088/metrics 2>/dev/null | awk -v k="$1" '$1==k{print int($2)}'; }
idle() { [ "$(curl -fsS -m 5 http://127.0.0.1:8088/metrics 2>/dev/null | awk '/^keystone_jobs_(active|queued)/{s+=$2}END{print s+0}')" = 0 ]; }
wait_idle() { for _ in $(seq 60); do idle && return 0; sleep 10; done; return 1; }
# Healthy = Protect's control and search connections and the search database all up, twice in a row.
healthy() {
  local ok=0 crashed=0
  for _ in $(seq 60); do
    # systemd is waiting to restart it: a crash loop, so do not wait the full 10 minutes
    [ "$(systemctl is-active keystone)" = activating ] && crashed=$((crashed+1)); [ $crashed -ge 4 ] && return 1
    if [ "$(metric keystone_controller_connected)" = 1 ] && [ "$(metric keystone_search_connected)" = 1 ] &&
       [ "$(metric keystone_search_db_healthy)" != 0 ]; then ok=$((ok+1)); [ $ok -ge 2 ] && return 0; else ok=0; fi
    sleep 10
  done; return 1
}

version() {
  local json latest now
  json=$(curl -fsS -m 30 'https://fw-update.ubnt.com/api/firmware-latest?filter=eq~~product~~AI-Key&filter=eq~~platform~~OrinNX256&filter=eq~~channel~~release') ||
    finish failed "could not reach Ubiquiti's firmware list"
  latest=$(python3 -c 'import json,re,sys
f=json.loads(sys.argv[1])["_embedded"]["firmware"]
v=[m.group(1) for x in f for m in [re.match(r"v?(\d+\.\d+\.\d+)", x["version"])] if m]
print(max(v, key=lambda s: [int(p) for p in s.split(".")]))' "$json" 2>/dev/null)
  [[ "$latest" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || finish failed "unexpected answer from Ubiquiti's firmware list"
  now=$(sed -n 's/^  firmware_version: "\(.*\)"$/\1/p' $C)
  [ "$latest" = "$now" ] && { say "already reporting $now"; exit 0; }
  # Never go backwards: Protect treats a lower version as a pending update.
  [ -n "$now" ] && [ "$(printf '%s\n' "$now" "$latest" | sort -V | tail -1)" = "$now" ] && { say "keeping $now ($latest is older)"; exit 0; }
  healthy || finish failed "Protect is not connected right now; trying again tomorrow"
  wait_idle || say "still busy after 10 minutes; restarting anyway"
  cp -p $C $C.prev
  if [ -n "$now" ]; then sed -i "s/^  firmware_version: .*/  firmware_version: \"$latest\"/" $C
  else sed -i "0,/^device:\$/s//device:\n  firmware_version: \"$latest\"/" $C; fi
  grep -q "firmware_version: \"$latest\"" $C || { cp -p $C.prev $C; finish failed "could not write the version into the config"; }
  systemctl restart keystone
  healthy && finish ok "now reporting AI Key version $latest (was ${now:-the built-in default})"
  cp -p $C.prev $C; systemctl restart keystone; finish failed "Keystone did not reconnect while reporting $latest; put back ${now:-the default}"
}

pick() { # newest non-prerelease that is old enough
  curl -fsS -m 30 "https://api.github.com/repos/$REPO/releases?per_page=20" > /run/ks-releases.json || return 1
  python3 -c 'import calendar,json,re,sys,time
old=time.time()-float(sys.argv[1])*86400
r=[x["tag_name"] for x in json.load(open("/run/ks-releases.json",encoding="utf-8")) if not x["draft"] and not x["prerelease"]
   and re.match(r"^v\d+\.\d+\.\d+$",x["tag_name"]) and calendar.timegm(time.strptime(x["published_at"],"%Y-%m-%dT%H:%M:%SZ"))<old]
print(max(r,key=lambda t:[int(p) for p in t[1:].split(".")]) if r else "")' "$MIN_AGE_DAYS"
}

pytest_() { up timeout 14400 /bin/sh -c "cd $S && exec python3 -m pytest -q -p no:cacheprovider --tb=short -rfE $*" > $R$W/tests.log 2>&1; }
tests() { # Skips only the tests for installers and Docker images, which are not used here.
  local rc
  pytest_ --ignore=tests/test_setup_scripts.py --ignore=tests/test_aio_entrypoint.py --ignore=tests/test_trusted_peers.py; rc=$?
  failures; rm -rf $R$W/tmp/*
  [ $rc -le 1 ] && grep -qE '[0-9]{4,} passed' $R$W/tests.log || return 2
  # Some tests have time limits that are tight for this CPU, so new failures get one more try on their own.
  comm -23 $R$W/failed $B/known-test-failures > $R$W/retry; [ -s $R$W/retry ] || return 0
  cp $R$W/tests.log $R$W/tests-first.log; chmod 644 $R$W/retry
  pytest_ @$W/retry; rc=$?; failures; rm -rf $R$W/tmp/*; [ $rc -le 1 ] || return 2
}
failures() { sed -nE 's/^(FAILED|ERROR) (tests|packages)/\2/p' $R$W/tests.log | sed 's/ - .*//' | sort -u > $R$W/failed; }

# The port's own scripts. Root downloads them directly: the clone in $S is writable by the account that runs the tests.
scripts() {
  local n=/run/keystone-port old=$B/scripts.old f changed=
  rm -rf $n; mkdir -m 700 $n
  curl -fsSL -m 120 "$PORT_SRC" 2>/dev/null | tar -xz -C $n --strip-components=1 2>/dev/null || { say "could not check for newer scripts; keeping the current ones"; return 0; }
  [ -s $n/deploy/bin/update.sh ] && [ -s $n/deploy/units/keystone.service ] && [ -s $n/deploy/setup-pg.sh ] || { say "the downloaded scripts are incomplete; keeping the current ones"; return 0; }
  mv $n/deploy/setup-pg.sh $n/deploy/bin/
  for f in $n/deploy/bin/*.sh; do bash -n $f || { say "$(basename $f) is damaged; keeping the current scripts"; return 0; }; done
  # Compare only what was downloaded: a file dropped from the port must not look like a change every week.
  for f in $(cd $n/deploy && find bin units known-test-failures -type f | sort); do cmp -s $n/deploy/$f $B/$f || changed="$changed $f"; done
  [ -n "$changed" ] || return 0
  local sum; sum=$(cd $n/deploy && find bin units known-test-failures -type f | sort | xargs sha256sum | sha256sum | cut -c1-16)
  grep -qxF "scripts $sum" $B/update-skip 2>/dev/null && { say "these scripts already failed here; waiting for newer ones"; return 0; }
  healthy || finish failed "Protect is not connected right now; trying again next week"
  wait_idle || say "still busy after 10 minutes; restarting anyway"
  rm -rf $old; mkdir -m 700 $old; cp -a $B/bin $B/units $B/known-test-failures $old/ || finish failed "could not back up the scripts"
  put_scripts $n/deploy; systemctl restart keystone
  if healthy; then
    echo "$(date '+%F %T %Z') ok: updated the scripts" >> $STATUS; say "updated the scripts:$changed"
    exec 9>&-; exec $B/bin/update.sh release "$@"   # continue with the new updater
  fi
  put_scripts $old; systemctl restart keystone; echo "scripts $sum" >> $B/update-skip
  healthy; finish failed "Keystone did not reconnect with the new scripts; put the old ones back"
}
put_scripts() { # rename into place, so a script that is running keeps its old copy
  local f
  for f in $1/bin/*; do install -m 755 $f $B/bin/.new && mv -f $B/bin/.new $B/bin/$(basename $f); done
  for f in $1/units/*; do install -m 644 $f $B/units/$(basename $f); install -m 644 $f /etc/systemd/system/$(basename $f); done
  install -m 644 $1/known-test-failures $B/known-test-failures; systemctl daemon-reload
  systemctl try-restart keystone-button keystone-clock keystone-local-ai   # Keystone's own restart does not reload these
}

release() {
  local tag=${1:-} base head new bad ours=cloudkey what
  scripts "$@"
  [ -n "$tag" ] || tag=$(pick) || finish failed "could not read Keystone's release list"
  [ -n "$tag" ] || { say "no release is old enough yet"; exit 0; }
  [[ "$tag" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] || finish failed "refusing odd tag $tag"
  [ "$(df --output=avail -m /srv | tail -1)" -gt 1000 ] || finish failed "less than 1 GB free on /srv"
  cp -L /etc/resolv.conf $R/etc/resolv.conf
  git_ rebase --abort 2>/dev/null; git_ checkout -q -f cloudkey && git_ clean -fdq || finish failed "the local repository is damaged"
  git_ fetch -q --prune --tags --force origin || finish failed "could not fetch from GitHub"
  # The port's changes are replayed onto the release, so compare the published commit, not the local one.
  if git_ fetch -q --force port cloudkey:refs/remotes/port/cloudkey 2>/dev/null; then
    [ "$(git_ rev-parse port/cloudkey)" = "$(cat $B/port-head 2>/dev/null)" ] || git_ merge-base --is-ancestor port/cloudkey cloudkey || ours=port/cloudkey
  else say "could not check for newer changes to the port"; fi
  what=$tag; [ $ours = cloudkey ] || what="$tag with the port's latest changes"
  if [ $ours = cloudkey ] && git_ merge-base --is-ancestor "$tag" cloudkey; then say "$tag is already included"; exit 0; fi
  base=$(git_ merge-base origin/main $ours); head=$(git_ rev-parse $ours)
  grep -qxF "$tag $head" $B/update-skip 2>/dev/null && { say "$tag already failed with these changes; waiting for a newer release"; exit 0; }
  skip() { git_ rebase --abort 2>/dev/null; git_ checkout -q -f cloudkey; git_ clean -fdq; echo "$tag $head" >> $B/update-skip; finish failed "$1; still running the previous version"; }

  say "trying $what"
  git_ checkout -q --no-track -B candidate $ours
  git_ merge-base --is-ancestor "$tag" candidate || git_ rebase -q --onto "$tag" "$base" candidate || skip "our changes do not fit $tag"
  # The Debian packages are fixed, so a release that needs newer ones must not be installed.
  up python3 - "$S/pyproject.toml" <<'E' || skip "$tag needs newer Python packages than the Cloud Key has"
import re, sys, tomllib
from importlib.metadata import version
from packaging.requirements import Requirement
bad = 0
for line in tomllib.load(open(sys.argv[1], "rb"))["project"]["dependencies"]:
    r = Requirement(line)
    if r.marker and not r.marker.evaluate(): continue
    try: ok = r.specifier.contains(version(r.name), prereleases=True)
    except Exception: ok = False
    if not ok: print("needs", line); bad = 1
sys.exit(bad)
E
  git_ diff --quiet cloudkey candidate -- docker/init-protect-db.sql || skip "$tag changes the database setup, which needs a person"

  ensure_venv || finish failed "could not prepare the tests; trying again next week"
  say "running the full test suite (this takes a while)"
  tests || skip "the tests for $tag did not finish"
  bad=$(comm -23 $R$W/failed $B/known-test-failures | head -5)
  [ -z "$bad" ] || { say "$bad"; skip "$tag failed $(comm -23 $R$W/failed $B/known-test-failures | wc -l) tests"; }

  # Build the new code tree beside the live one, then swap directories.
  new=$R/opt/keystone.new; rm -rf $new; cp -a $R/opt/keystone $new; rm -rf $new/keystone $new/keystone_perception
  cp -r $R$S/src/keystone $new/keystone && cp -r $R$S/packages/keystone-perception/src/keystone_perception $new/ &&
    cp $R$S/LICENSE $R$S/NOTICE $new/ || skip "could not prepare $tag"
  find $new -name __pycache__ -prune -exec rm -rf {} +; chown -R 0:0 $new; chmod -R u=rwX,go=rX $new
  healthy || { rm -rf $new; finish failed "Protect is not connected right now; trying $tag again next week"; }
  wait_idle || say "still busy after 10 minutes; restarting anyway"
  systemctl stop keystone
  rm -rf $B/backup; mkdir -m 700 $B/backup
  # Small state only: models never change here and the search database belongs to Protect.
  tar -C $R/var/lib/keystone --exclude=./models -cf $B/backup/state.tar . && cp -p $C $B/backup/config.yaml &&
    cp -a $R/opt/keystone $B/backup/code && sync && touch $B/backup/pending && sync &&
    rm -rf $R/opt/keystone && mv $new $R/opt/keystone || { if [ -e $B/backup/pending ]; then restore; else systemctl start keystone; fi; skip "could not back up or swap"; }
  systemctl start keystone
  if healthy; then
    git_ checkout -q -B cloudkey candidate; git_ branch -q -D candidate; rm -f $B/backup/pending
    [ $ours = cloudkey ] || echo $head > $B/port-head
    finish ok "updated to $what"
  fi
  say "$tag did not reconnect to Protect; restoring"
  journalctl -u keystone --no-pager -o cat -n 40 | cut -c1-300 > $B/update-failure.log
  restore; healthy && skip "$tag did not reconnect to Protect and was rolled back"
  skip "$tag was rolled back but Keystone is still not connected"
}

recover() { :; }  # the interrupted-update check below does the work

restore() {
  systemctl stop keystone
  rm -rf $R/opt/keystone && cp -a $B/backup/code $R/opt/keystone
  find $R/var/lib/keystone -mindepth 1 -maxdepth 1 ! -name models -exec rm -rf {} +
  tar -C $R/var/lib/keystone -xpf $B/backup/state.tar; cp -p $B/backup/config.yaml $C
  sync; rm -f $B/backup/pending; systemctl start keystone
}

case "${1:-}" in
  status) git_ log -1 --format='running: %h, on top of %(describe:tags,abbrev=0)' cloudkey; tail -n 5 $STATUS 2>/dev/null || echo "no update has run yet"; exit ;;
  version|release|recover) exec 9> /run/keystone-update.lock
    # The daily version check can hold the lock for 10 minutes; the weekly update must not skip a week because of it.
    w=0; [ "$1" = release ] && w=1800; flock -w $w 9 || { echo "another update is running"; exit 0; }
    # Left over only if power was lost mid-install: that version was never confirmed, so go back.
    [ -e $B/backup/pending ] && { restore; echo "$(date '+%F %T %Z') recovered: an interrupted update was undone" >> $STATUS; say "an interrupted update was undone"; }
    "$@" ;;
  *) sed -n 2,6p "$0"; exit 1 ;;
esac
