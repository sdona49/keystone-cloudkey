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
- After a button reset the old console keeps polling with its old password, so `invalid credentials` warnings are normal
  until it is adopted again. Login backoff is off while unadopted, because it used to block Adopt.
- While unadopted, any console that can reach it may adopt it. The search database accepts any address, over TLS and
  with the password Protect sets.

## Tested
On a real UC-CK with Protect 7.4.119: Remove, button reset, Adopt after each, and events indexed afterwards. With
synthetic releases: install, rollback and a killed install.

Not tested: a second physical console, a power cut, a real upstream release installed by the timer, a newer AI Key
version. Do not hold reset while applying power: Ubiquiti's own reset may run and erase Keystone.

## Device setup not covered by the scripts
Notes for a rebuild, not a complete installer. `R=/srv/keystone/root` is a Debian 13 armhf root filesystem.

- Copy `deploy/bin` and `deploy/units` to `/srv/keystone`, the units to `/etc/systemd/system`, `config.yaml` to
  `$R/etc/keystone` and `known-test-failures` to `/srv/keystone`. Run `setup-pg.sh` once.
- Turn off Ubiquiti's button handler with `ubnt-systool resetbutton false` **before** enabling `keystone-button`.
  Check it again after any Ubiquiti firmware change.
- Mask `unifi.service`; the device cannot run both.
- Users in `$R/etc/passwd`: 10001 runs Keystone, 10002 runs the updater and its tests, 5432 runs PostgreSQL.
- `$R/etc/ld.so.conf.d/00-keystone.conf` lists the `openblas-pthread`, `blas` and `lapack` directories under
  `/usr/lib/arm-linux-gnueabihf`; then run `ldconfig` in the chroot.
- The updater needs git, pytest, pytest-asyncio and CA certificates in `$R`, and a clone of the `cloudkey` branch at
  `$R/var/lib/keystone-update/src` owned by 10002, with `origin` set to the upstream Keystone repository.

## Not included
Models, compiled libraries and the root filesystem. MobileCLIP2 is under Apple's research-only model licence, so it must
not be published here. Private keys, adoption state and the real console address also stay on the device.
