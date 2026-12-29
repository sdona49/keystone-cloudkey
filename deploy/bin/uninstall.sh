#!/bin/bash
# Remove Keystone and bring UniFi Network back. Deletes Keystone's search database and face data.
# Only its MAC stays, in /srv/keystone-mac, for a later reinstall. Delete that file to start over as a new device.
[ "$1" = --yes ] || { echo "This deletes Keystone and its data. Run: $0 --yes"; exit 1; }
systemctl disable --now keystone-update.timer keystone-update-version.timer; systemctl disable keystone-update-recover; systemctl stop keystone-update keystone-update-version
systemctl disable --now keystone-button; ubnt-systool resetbutton true   # Ubiquiti's own reset again
systemctl disable --now keystone keystone-postgres keystone-clock keystone-local-ai keystone-ai-port
systemctl stop keystone-mounts   # it has no [Install] section, so disable --now leaves it marked as running
/srv/keystone/bin/clock.sh stop; /srv/keystone/bin/mounts.sh down
grep -q /srv/keystone /proc/mounts && { echo "Still mounted, nothing deleted:"; grep /srv/keystone /proc/mounts; exit 1; }
rm -f /etc/systemd/system/keystone{,-button,-local-ai,-ai-port,-postgres,-mounts,-clock,-update,-update-version,-update-recover}.service /etc/systemd/system/keystone-update{,-version}.timer; systemctl unmask unifi; systemctl daemon-reload
# Protect 7.4.119 dropped every connection after a reinstall with a new MAC, so a reinstall reuses this one.
grep -oE '"mac": *"[0-9A-F]{12}"' /srv/keystone/root/var/lib/keystone/device-state.json 2>/dev/null | grep -oE '[0-9A-F]{12}' > /srv/keystone-mac || rm -f /srv/keystone-mac
cd / && rm -rf --one-file-system /srv/keystone; systemctl start unifi; systemctl is-active unifi
