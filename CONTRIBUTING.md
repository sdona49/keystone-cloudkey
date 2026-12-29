# Contributing

- **Bugs:** open an issue with the form. Issues are public, so remove passwords, addresses and camera names from logs.
- **Security problems:** see [SECURITY.md](SECURITY.md), not a public issue.
- **Keystone itself:** if it also happens on other hardware, report it to
  [the Keystone project](https://github.com/seeARMS/keystone).
- **Changes:** open an issue before a large change, and keep one topic per pull request. Changes to Keystone's source go
  to the `cloudkey` branch, everything else to `main`.
- **Checks:** run `bash tools/ci.sh` before you push. CI runs the same. Say what you tested on a real Cloud Key and what
  you did not, because CI has no Cloud Key.
- **Care with `deploy/`:** devices install it from `main` every week, as root.
- **Releases:** add a part for the new version at the top of [CHANGELOG.md](CHANGELOG.md), push it, then push the tag:
  `git tag -a v0.1.15-cloudkey.4 -m v0.1.15-cloudkey.4 && git push origin v0.1.15-cloudkey.4`. GitHub runs the checks and
  publishes the release with those notes. Tag `main` only: a tag on `cloudkey` would confuse the updater on devices.
- **Licence:** contributions are under the [Apache License 2.0](LICENSE).
