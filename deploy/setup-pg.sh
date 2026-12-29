#!/bin/bash
# First-time database setup, run once on the Cloud Key.
set -e
HOST=$(sed -n 's/^  host: *//p' /srv/keystone/root/etc/keystone/config.yaml | head -1); [ -n "$HOST" ] || { echo 'set controller.host in config.yaml first'; exit 1; }
R=/srv/keystone/root; P=/var/lib/postgresql/17; B=/usr/lib/postgresql/17/bin
pg() { chroot --userspec=5432:5432 --groups=5432 $R /usr/bin/env -i PATH=/usr/bin LC_ALL=C.UTF-8 HOME=/tmp "$@"; }
[ -e $R$P/PG_VERSION ] && { echo "database already exists"; exit 0; }
install -d -o 5432 -g 5432 -m 700 $R$P; install -d -o 5432 -g 5432 -m 755 $R/run/postgresql
pg $B/initdb -D $P -E UTF8 --locale=C.UTF-8 --auth=peer >/dev/null
pg /usr/bin/openssl req -new -x509 -days 3650 -nodes -subj /CN=keystone-postgres -out $P/server.crt -keyout $P/server.key 2>/dev/null
chmod 600 $R$P/server.key
cat >> $R$P/postgresql.conf <<C
listen_addresses = '*'
unix_socket_directories = '/run/postgresql'
ssl = on
ssl_min_protocol_version = 'TLSv1.2'
shared_buffers = 96MB
effective_cache_size = 512MB
maintenance_work_mem = 96MB
max_connections = 40
jit = off
C
cat > $R$P/pg_hba.conf <<C
local   all             postgres                          peer
local   all             keystone                          peer
hostssl unifi-protect   unifi-protect   $HOST/32   scram-sha-256
host    all             all             0.0.0.0/0         reject
host    all             all             ::/0              reject
C
chown 5432:5432 $R$P/pg_hba.conf
systemctl start keystone-postgres; for i in $(seq 30); do pg $B/pg_isready -q -h /run/postgresql && break; sleep 1; done
pg $B/psql -X -h /run/postgresql -U postgres -v ON_ERROR_STOP=1 -q -f /opt/keystone/init-protect-db.sql
pg $B/psql -X -h /run/postgresql -U postgres -d unifi-protect -Atc "select extname||' '||extversion from pg_extension order by 1"
