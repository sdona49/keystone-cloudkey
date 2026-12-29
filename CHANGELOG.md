# Changelog

Versions are named after the Keystone release they are built on, plus a number that goes up with each release of this
port: `v0.1.15-cloudkey.2` would be the second release on Keystone 0.1.15.

The installer and the weekly update always use the newest `main` and `cloudkey` branches, not a tag. The tags show what
changed and when.

## v0.1.15-cloudkey.1 (2026-12-30)
First release. Keystone's source is the `cloudkey` branch at `5071bbf`.

- An installer for any UniFi Cloud Key Gen1, with search, faces and licence plates.
- Adopt, Remove and the reset button work like on a real AI Key. A reinstall is the same device to Protect.
- The light is blue while adopted, white while not, and flashes white during a button reset.
- Weekly updates on the device, with tests before and a rollback after.
- Optional extras, off until you turn them on with `features.sh`: speech-to-text, written descriptions, and detection for
  third-party cameras. The camera one has not been tested with a real third-party camera.
- Benchmarks, and a script to measure your own Cloud Key.

Tested on one Cloud Key with Protect 7.4.119. README.md says what was and was not tested.
