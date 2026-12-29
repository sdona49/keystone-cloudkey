#!/bin/sh
# PostgreSQL 17 + the pgvector build, set up with Keystone's own SQL. Loopback only.
B=/usr/lib/postgresql/17/bin; D=/bench/pg; export LC_ALL=C.UTF-8
rm -rf $D; mkdir -p $D; chown postgres $D; chmod 700 $D
s() { perl -e '$) = "5432 5432"; $( = 5432; $< = $> = 5432; exec @ARGV or die $!' -- "$@"; }
s $B/initdb -D $D -E UTF8 --locale=C.UTF-8 -A trust >/dev/null || exit 1
cat >> $D/postgresql.conf <<C
listen_addresses='127.0.0.1'
port=15432
unix_socket_directories='/tmp'
shared_buffers=64MB
max_connections=20
jit=off
dynamic_shared_memory_type=mmap
C
s $B/pg_ctl -D $D -w -l $D/log start >/dev/null || { cat $D/log; exit 1; }
P="s $B/psql -h /tmp -p 15432 -U postgres -v ON_ERROR_STOP=1 -At"
$P -f /opt/keystone/init-protect-db.sql >/dev/null && $P -d unifi-protect -c "select extname,extversion from pg_extension order by 1" | tr '\n' ' '; echo
