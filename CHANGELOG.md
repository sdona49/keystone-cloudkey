# Changelog

Versions are named after the Keystone release they are built on, plus a number that goes up with each release of this
port: `v0.1.15-cloudkey.3` is the third release, on Keystone 0.1.15.

The installer and the weekly update always use the newest `main` and `cloudkey` branches, not a tag. The tags show what
changed and when.

## v0.1.15-cloudkey.3 (2026-12-30)
Keystone source: `cloudkey` at `5071bbf`.

- Optional extras, off until you turn them on with `features.sh`: speech-to-text, written descriptions and detection for
  third-party cameras. The camera one has not been tested with a real third-party camera.
- Descriptions look closely where Protect saw someone. In 149 test photos of people, 93% named the person, up from 83%.
- Speech waits up to 75 seconds for the description of the same event, because Protect gives a description 120 seconds.
- Version tags, this changelog, and a check that runs before each release.

## v0.1.15-cloudkey.2 (2026-12-29)
Keystone source: `cloudkey` at `f4b946a`.

- The light is blue while adopted, white while not, and flashes white during a button reset.
- Benchmarks, and a script to measure your own Cloud Key.
- Security policy, contributing notes, issue form, licence texts and automatic checks.

## v0.1.15-cloudkey.1 (2026-12-29)
Keystone source: `cloudkey` at `f4b946a`.

- First release: an installer for any Cloud Key Gen1, with search, faces and licence plates.
- Adopt, Remove and the reset button work like on a real AI Key. A reinstall is the same device to Protect.
- Weekly updates on the device, with tests before and a rollback after.
