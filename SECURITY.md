# Security

## Supported versions
Fixes go to `main` and the `cloudkey` branch, and into the next release. Older releases get none.

## Report a vulnerability
Please do not open a public issue. Use **Security > Report a vulnerability** on this repository, which only the
maintainer can see. Say what is affected, how to reproduce it and what an attacker gains. Remove passwords, tokens,
addresses and camera names from logs first.

Problems in Keystone itself, rather than in this port, belong to
[the Keystone project](https://github.com/seeARMS/keystone/security).

One person maintains this, so there is no guaranteed response time.

## What to know before you run it
- The installer and the scripts in `/srv/keystone/bin` run as root on the Cloud Key.
- The Cloud Key installs new scripts from this repository's `main` branch every week, also as root. **Whoever can push
  here controls every device that uses it.** To decide for yourself what runs, turn updates off with
  `systemctl disable --now keystone-update.timer`, or fork it, copy the release `binaries-1` to your fork, and change the
  repository address at the top of `install.sh` and `deploy/bin/update.sh`.
- Everything the installer downloads is checked against a SHA-256 list in this repository. The exceptions are the
  installer files and Keystone's source, which come from GitHub over HTTPS.
- Keystone, its database and the code it downloads for updates run as separate unprivileged users.
- Descriptions of what your cameras saw, and the names of recognised faces, are written to the system log in
  `/var/log/journal`. Removing the AI Key in Protect does not clear it.
- While it is not adopted, any console that can reach it may adopt it, with the well-known default login. Keep it on a
  network you trust, and do not expose it to the internet.
