# Keystone on a UniFi Cloud Key Gen1

[![CI](https://github.com/sdona49/keystone-cloudkey/actions/workflows/ci.yml/badge.svg)](https://github.com/sdona49/keystone-cloudkey/actions/workflows/ci.yml)

Turns a UniFi Cloud Key Gen1 (UC-CK) into a virtual AI Key for UniFi Protect, using
[Keystone](https://github.com/seeARMS/keystone). Search, faces and licence plates work. Speech-to-text, written
descriptions and detection for third-party cameras are [optional extras](#optional-extras), off until you turn them on.
[BENCHMARKS.md](BENCHMARKS.md) has the measured speeds.
Not made, supported or endorsed by Ubiquiti.

<img src="docs/speed.png" width="640" alt="Bar chart of seconds per picture on the Cloud Key, this port against the same model on ONNX Runtime. Picture for search: 1.3 and 3.3. Find faces: 0.98 and 2.8. Find licence plates: 0.98 and 2.6. Recognise one face: 0.24 and 0.51.">

**Before you install:** this switches UniFi Network off on the Cloud Key, runs as root, updates itself from this
repository every week, and may void Ubiquiti's support for the device. It has been tested on one Cloud Key.
[SECURITY.md](SECURITY.md) says what to think about first.

## Install
1. **Move UniFi Network off this Cloud Key first** if it manages your network. The installer switches it off.
2. Update the Cloud Key to its latest firmware (1.1.x) and enable SSH.
3. Log in over SSH as root and run:

```sh
curl -fsSL https://raw.githubusercontent.com/sdona49/keystone-cloudkey/main/install.sh | bash
```

   To read the script before you run it:

```sh
curl -fsSL https://raw.githubusercontent.com/sdona49/keystone-cloudkey/main/install.sh -o install.sh
less install.sh
bash install.sh
```

4. In UniFi Protect, open **UniFi Devices** and adopt the AI Key. If it asks for a login, use `ubnt` / `ubnt`.
5. Open Protect in a web browser. In **Settings > Intelligence**, turn **Basic Understanding** off, then on again, and press
   **Apply Changes**. On Protect 7.4 it can show as on after a new adoption while Protect sends no events. On one console,
   doing this in the iOS app did not help and doing it in the browser did. Protect keeps this setting itself, and
   we found no way for an AI Key to change it, so Keystone can't do it for you. Each camera also needs **Smart Detections** on.
6. Leave it powered on for about two hours while it prepares its word list. Searches may be slow or incomplete until
   then. A restart continues where it stopped.

It downloads about 450 MB and needs 3 GB free. Run the command again if a download fails. If the last step fails, it
switches UniFi Network back on.

**To uninstall,** remove the AI Key in Protect first, then run `/srv/keystone/bin/uninstall.sh --yes`. Only its MAC
address stays, in `/srv/keystone-mac`, so a reinstall is the same device to Protect. If Protect still lists the old
entry after a reinstall, remove it, then adopt again.

**Model licences:** MobileCLIP2 (search) and InsightFace (faces) are for non-commercial research only. The installer
downloads them from their original sources and asks you to accept that you are responsible for complying. See
[THIRD_PARTY.md](THIRD_PARTY.md) for everything else.

**Do not hold reset while applying power.** Ubiquiti's own reset may run and erase Keystone.

## Optional extras
Keystone's own versions of these are too slow for this CPU, so the port brings smaller ones. As root on the Cloud Key:

```sh
/srv/keystone/bin/features.sh                    # what is on
/srv/keystone/bin/features.sh speech on          # or: descriptions on, cameras on
/srv/keystone/bin/features.sh speech best        # adds a larger model, for as much of a clip as time allows
/srv/keystone/bin/features.sh speech small       # an older, less accurate model
/srv/keystone/bin/features.sh speech off
```

<img src="docs/features.png" width="840" alt="Terminal output of features.sh: speech is on, descriptions are on and cameras are off, followed by its help text, which lists the same commands as above.">

- **speech:** writes down what people say in a clip, in English only. Downloads 130 MB. Also turn on speech for your
  cameras in Protect. `speech best` downloads another 660 MB, takes about 15 minutes to install and uses about 700 MB of
  memory while it writes. Expect mistakes when people are far from the camera or talk over each other.
- **descriptions:** one sentence per event, like "A man walking a dog on a street". Downloads 710 MB, keeps 250 MB, and
  takes about 5 minutes to convert. The model is small, so expect it to be wrong now and then. It uses a recognised
  person's name in place of "a man" when the event has one known face.
- **cameras:** finds people, vehicles and animals for third-party ONVIF cameras, as a virtual AI Port that you adopt in
  Protect. Meant for one camera at up to 1080p with a key frame every one or two seconds. It only sees key frames, so a
  quick pass between two of them can be missed. The AI Port takes over port 443, so the Cloud Key's own web page is not
  reachable while it is on. **Not yet tested with a real third-party camera.**

Speech and descriptions run in `keystone-local-ai.service`. It listens on the Cloud Key only, runs as a user that cannot
read Keystone's data, and sends nothing anywhere. The model for descriptions stays loaded. The one for
speech loads when needed and leaves memory after 5 idle minutes.
Each command restarts Keystone and puts the old settings back if it does not reconnect to Protect.

**With several cameras,** start with descriptions on and speech off. The Cloud Key does one thing at a time and Protect waits
120 seconds, so on a busy hour it drops what comes too late, speech first. Your recordings and Protect's own detections are
not affected. [BENCHMARKS.md](BENCHMARKS.md#how-many-events-it-keeps-up-with) has the numbers.

## What is here
- `install.sh`, `install/`: the installer, and the checksums of everything it downloads.
- `deploy/`: config, systemd units and scripts installed under `/srv/keystone`.
- `tools/`: conversion, test and benchmark scripts. [tools/BUILDING.md](tools/BUILDING.md) covers the compiled files.
- `BENCHMARKS.md`: speed, accuracy and heat. `tools/benchmark.sh` measures your own Cloud Key.
  `tools/capacity.py` estimates how many events an hour it keeps up with.
- `CHANGELOG.md`: what changed in each [release](https://github.com/sdona49/keystone-cloudkey/releases).
- `docs/`: the pictures on this page.
- `licenses/`: licence texts for the compiled files in the release `binaries-1`.
- `cloudkey` branch: Keystone's source plus our commits. Updates replay these onto each new release.

## Updates
Everything runs on the Cloud Key, with no other machine involved.

- `keystone-update.timer` (weekly): takes the newest release at least 3 days old, rebases our commits, runs the test
  suite on the device, installs, and rolls back if Protect does not reconnect.
  It also installs newer changes to this port: Keystone changes from the `cloudkey` branch go through the same tests and
  rollback, and scripts from `main` are put back if Protect does not reconnect. The scripts run as root, so whoever can
  push to this repository controls every device that uses it.
- `keystone-update-version.timer` (daily): reports Ubiquiti's latest AI Key version, so Protect never offers one.
- `keystone-update-recover.service`: undoes an update that was killed or lost power, at once or at the next boot.
- `deploy/known-test-failures`: tests that already fail on this CPU. Only failures not listed there block an update.
- `/srv/keystone/bin/update.sh status` shows the last results.

The Debian packages, ncnn, pgvector and models are fixed. A release that needs newer ones is skipped.

## Adoption and reset
Behaves like a real AI Key. `controller.host: auto` learns the console from its adoption request.

- **Remove in Protect** or **hold reset 5-10 s**: factory default. Erases console, faces, history and search index;
  keeps the MAC, models, software and updater. A 1-4 s press reboots.
- **Light:** white until adopted. It then pulses blue until Protect sends the first camera event, and stays blue from then
  on. If it still pulses after someone walked past a camera, do step 5 of [Install](#install) again. It flashes white during
  a button reset, follows Keystone within seconds, and turns white if Keystone stops answering for 3 minutes.
- Ubiquiti's own button handler is off (`infctld -n`), because its reset reformats the storage Keystone lives on.
- If Protect accepts the login but drops the connection (`Control WSS closed (close_code=1006)`), it probably still lists
  this device under another MAC. Remove the old entry in Protect, then adopt again.
- **Before you pass the Cloud Key on,** remove it in Protect, then clear the system log. Keystone writes its descriptions of
  events there, and a reset leaves the log alone:
  `systemctl stop systemd-journald.socket systemd-journald; rm -f /var/log/journal/*/*.journal*; reboot`.
- `tools/pair.sh` tests adopt, remove, reset and re-adopt between two mock consoles on loopback.
- After a button reset the old console keeps polling with its old password, so `invalid credentials` warnings are normal
  until it is adopted again. Login backoff is off while unadopted, because it used to block Adopt.
- While unadopted, any console that can reach it may adopt it. The search database accepts any address, over TLS and
  with the password Protect sets.

## Tested
On one real UC-CK with Protect 7.4.119: install, uninstall, reinstall, Remove, button reset, Adopt after each, and events
indexed afterwards. With
synthetic releases: install, rollback and a killed install. The light with simulated readings, and by eye while adopted.
The extras: downloads, conversion, and each model called through Keystone's own code on the device, with test clips and photos.

Descriptions also ran on 16 real Protect events, from the event's arrival to its sentence in 15 to 90 seconds, and once in
116 when 35 seconds of speech arrived with it. Protect allows 120. Speech now waits for the description, and an event with
60 seconds of speech then took 66. Some of the sentences were wrong. Three real speech clips of 35 to 60 seconds took 24 to
61 seconds to write down, with some words wrong. Only the first 60 seconds of a clip are written down.
Those clips used the older speech model. With `speech best`, three test sentences spoken near a camera came back with all 26
words right, 98 seconds after Protect asked, 56 of them spent waiting for the descriptions. In about ten other clips, of
people talking further away, many words were wrong.

Not tested: a real third-party camera, a full reinstall with the latest scripts, a second physical console, a power cut, a real upstream release installed by the timer, a newer AI Key version.

## Help and contributing
Open an issue for a bug in this port, and report security problems privately as [SECURITY.md](SECURITY.md) says.
[CONTRIBUTING.md](CONTRIBUTING.md) covers changes and the checks to run.

## Licence
[Apache-2.0](LICENSE), like Keystone. The compiled files and models have their own licences; see
[THIRD_PARTY.md](THIRD_PARTY.md).
