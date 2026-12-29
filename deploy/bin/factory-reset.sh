#!/bin/bash
# Return Keystone to a factory-default AI Key: no console, faces, history or search index. Keeps the MAC, models,
# software and updater. Runs before every Keystone start and acts only if something asked for a reset:
# Remove in Protect and the reset button both leave the marker. It goes last, so an interrupted reset runs again.
set -euo pipefail
B=/srv/keystone; R=$B/root; S=$R/var/lib/keystone; M=$S/factory-reset; P=/usr/lib/postgresql/17/bin
[ -e $M ] || exit 0
echo "factory reset: erasing"
pg() { chroot --userspec=5432:5432 --groups=5432 $R /usr/bin/env -i PATH=/usr/bin LC_ALL=C.UTF-8 HOME=/tmp "$@"; }
sql() { pg $P/psql -X -q -h /run/postgresql -U postgres -v ON_ERROR_STOP=1 "$@"; }
for _ in $(seq 60); do pg $P/pg_isready -q -h /run/postgresql && break; sleep 1; done
sql -c 'DROP DATABASE IF EXISTS "unifi-protect" WITH (FORCE)' -c 'ALTER ROLE "unifi-protect" PASSWORD NULL'
sql -f /opt/keystone/init-protect-db.sql
# The MAC is hardware identity on a real AI Key, so it survives.
chroot --userspec=10001:10001 --groups=10001 $R /usr/bin/python3 - <<'E'
import json, os
os.chdir("/var/lib/keystone")
try: mac = json.load(open("device-state.json", encoding="utf-8"))["mac"]
except (OSError, ValueError, KeyError): mac = None
with open("device-state.tmp", "w") as f:
    json.dump({"mac": mac} if mac else {}, f); f.flush(); os.fsync(f.fileno())
os.chmod("device-state.tmp", 0o600); os.replace("device-state.tmp", "device-state.json")
E
find $S -mindepth 1 -maxdepth 1 ! -name models ! -name tags.npz ! -name device-state.json ! -name factory-reset -exec rm -rf {} +
# The updater's backup holds the same private data, and a rollback must not bring the old console back.
[ ! -e $B/backup/state.tar ] || tar -C $S --exclude=./models --exclude=./factory-reset -cf $B/backup/state.tar .
sync; rm -f $M; sync
echo "factory reset: done, ready to adopt"
