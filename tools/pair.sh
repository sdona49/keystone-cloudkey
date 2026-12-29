#!/bin/bash
B=/srv/keystone; R=$B/root; T=/tmp/pair; L=/usr/lib/arm-linux-gnueabihf; P=/usr/lib/postgresql/17/bin
pg() { chroot --userspec=5432:5432 --groups=5432 $R /usr/bin/env -i PATH=/usr/bin LC_ALL=C.UTF-8 HOME=/tmp "$@"; }
ks() { chroot --userspec=10001:10001 --groups=10001 $R /usr/bin/env -i PATH=/usr/bin:/usr/sbin LC_ALL=C.UTF-8 HOME=$T PYTHONPATH=$T/src PYTHONDONTWRITEBYTECODE=1 KEYSTONE_CONFIG=$T/config.yaml KEYSTONE_NCNN_LIB=/opt/libncnn.so LD_LIBRARY_PATH=$L/openblas-pthread:$L/blas:$L/lapack "$@"; }
trap 'pg $P/pg_ctl -D $T/pg -m immediate stop >/dev/null 2>&1; rm -rf $R$T; echo FINISHED' EXIT
install -d -o 5432 -g 5432 -m 700 $R$T/pg; install -d -m 777 $R$T/run; install -d -o 10001 -g 10001 $R$T/state $R$T/A $R$T/B; chown 10001 $R$T
ln -s /var/lib/keystone/models $R$T/state/models
pg $P/initdb -D $T/pg -E UTF8 --locale=C.UTF-8 --auth=trust >/dev/null && pg $P/pg_ctl -w -D $T/pg -o "-c listen_addresses= -c unix_socket_directories=$T/run -c shared_buffers=16MB" -l $T/pg/log start >/dev/null
q() { pg $P/psql -X -qAt -h $T/run -U postgres "$@"; }
q -v ON_ERROR_STOP=1 -f /opt/keystone/init-protect-db.sql
sed -e 's/^state_dir:.*/state_dir: \/tmp\/pair\/state/' -e 's/^  host: .*/  host: auto\n  control_port: 17442\n  search_port: 17443\n  media_port: 17444/' -e 's#host=/run/postgresql#host=/tmp/pair/run#' -e 's/^device:/device:\n  bind_host: 127.0.0.1\n  mgmt_port: 18080\n  discovery_enabled: false/' -e 's/^web:/web:\n  port: 18088/' $R/etc/keystone/config.yaml > $R$T/config.yaml; chmod 644 $R$T/config.yaml
echo "== console A"; ks /usr/bin/python3 $T/pair.py A || tail -25 $R$T/log-A
q -c "ALTER ROLE \"unifi-protect\" PASSWORD 'old'"; q -d unifi-protect -c 'CREATE TABLE private_index(x int)'
sed -e "s#^B=/srv/keystone; R=\$B/root; S=\$R/var/lib/keystone;#B=$R$T/none; R=$R; S=$R$T/state;#" -e "s#/run/postgresql#$T/run#g" -e "s#\"/var/lib/keystone\"#\"$T/state\"#" $B/bin/factory-reset.sh.new > $R$T/fr.sh
echo "== factory reset (test paths: $(sed -n 6p $R$T/fr.sh))"; grep -c '/var/lib/keystone' $R$T/fr.sh; bash $R$T/fr.sh; echo "rc=$?"
ls -A $R$T/state; cat $R$T/state/device-state.json; echo; echo "old index tables: $(q -d unifi-protect -c "select count(*) from pg_tables where tablename='private_index'")  password set: $(q -c "select rolpassword is not null from pg_authid where rolname='unifi-protect'")  extensions: $(q -d unifi-protect -c "select string_agg(extname,',') from pg_extension")"
echo "== second run is a no-op"; bash $R$T/fr.sh; echo "rc=$?"
echo "== console B"; ks /usr/bin/python3 $T/pair.py B || tail -25 $R$T/log-B
grep -hE 'WARN|ERROR|Traceback|Learned' $R$T/log-A $R$T/log-B | cut -c1-200 | tail -20
