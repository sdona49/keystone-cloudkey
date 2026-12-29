#!/bin/bash
# run.sh postgres | local-ai | keystone ARGS... | python ARGS...   (always as an unprivileged user inside the folder)
R=/srv/keystone/root; what=$1; shift
L=/usr/lib/arm-linux-gnueabihf
E=(/usr/bin/env -i PATH=/usr/bin:/usr/sbin LC_ALL=C.UTF-8 TZ=$(cat /etc/timezone))
case "$what" in
postgres) exec chroot --userspec=5432:5432 --groups=5432 $R "${E[@]}" /usr/lib/postgresql/17/bin/postgres -D /var/lib/postgresql/17 ;;
local-ai)  # reads its models only: another user, so it cannot open Keystone's data
  E+=(HOME=/tmp PYTHONPATH=/opt/local-ai/site PYTHONDONTWRITEBYTECODE=1 LD_LIBRARY_PATH=$L/openblas-pthread:$L/blas:$L/lapack)
  exec chroot --userspec=10003:10003 --groups=10003 $R "${E[@]}" /usr/bin/python3 /opt/local-ai/local_ai.py 2> >(grep --line-buffered -vE '^Schema error|^$' >&2) ;;
keystone|python)
  [ "$what" = keystone ] && set -- -m keystone.cli "$@"
  E+=(HOME=/var/lib/keystone PYTHONPATH=/opt/keystone PYTHONDONTWRITEBYTECODE=1 KEYSTONE_CONFIG=/etc/keystone/config.yaml
      KEYSTONE_NCNN_LIB=/opt/libncnn.so LD_LIBRARY_PATH=$L/openblas-pthread:$L/blas:$L/lapack ${MODE:+MODE=$MODE})
  # Debian's onnxruntime prints ~1,000 harmless schema lines per start, which would trip the journal's rate limit.
  exec chroot --userspec=10001:10001 --groups=10001 $R "${E[@]}" /usr/bin/python3 "$@" 2> >(grep --line-buffered -vE '^Schema error|^$' >&2) ;;
esac
