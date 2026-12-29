# Keystone on a UniFi Cloud Key Gen1

Runs [Keystone](https://github.com/seeARMS/keystone) (Apache-2.0, unofficial virtual AI Key for UniFi Protect) on a
UC-CK: 32-bit ARM, 2 GB RAM, kernel 3.10. Search, faces and plates only.

- `cloudkey` branch: Keystone's source plus our commits. Updates rebase these onto each new release.
- `deploy/`: config, systemd units and scripts installed under `/srv/keystone` on the device.
- `tools/`: model conversion, cross-build and benchmark scripts used for the port.

## Updates
Everything runs on the Cloud Key, with no other machine involved.

- `keystone-update.timer` (weekly): takes the newest release at least 3 days old, rebases our commits, runs the test
  suite on the device, installs, and rolls back if Protect does not reconnect.
- `keystone-update-version.timer` (daily): reports Ubiquiti's latest AI Key version, so Protect never offers one.
- `keystone-update-recover.service`: undoes an update that was killed or lost power, at once or at the next boot.
- `deploy/known-test-failures`: tests that already fail on this CPU. Only failures not listed there block an update.
- `/srv/keystone/bin/update.sh status` shows the last results.

The Debian packages, ncnn, pgvector and models are fixed. A release that needs newer ones is skipped.

## Adoption and reset
Behaves like a real AI Key. `controller.host: auto` learns the console from its adoption request.

- **Remove in Protect** or **hold reset 5-10 s**: factory default. Erases console, faces, history and search index;
  keeps the MAC, models, software and updater. A 1-4 s press reboots.
- Ubiquiti's own button handler is off (`infctld -n`), because its reset reformats the storage Keystone lives on.
- `tools/pair.sh` tests adopt, remove, reset and re-adopt between two mock consoles on loopback.

## Not included
Models, compiled libraries and the root filesystem. MobileCLIP2 is under Apple's research-only model licence, so it must
not be published here. Private keys, adoption state and the real console address also stay on the device.
