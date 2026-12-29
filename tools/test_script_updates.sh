#!/bin/bash
# Test how update.sh replaces its own scripts, with system commands stubbed. Usage: test_script_updates.sh DEPLOY_DIR
set -u; T=$(mktemp -d); D=$1; mkdir -p $T/{stub,ks,sys,pkg/x/deploy,git}
for c in systemctl curl install sleep; do :; done
printf '#!/bin/bash\necho "systemctl $*" >> %s/log\n[ "$1" = is-active ] && echo active; exit 0\n' $T > $T/stub/systemctl
printf '#!/bin/bash\nexit 0\n' > $T/stub/sleep; chmod +x $T/stub/*
fresh() { rm -rf $T/ks/* $T/log; mkdir -p $T/ks; cp -r $D/bin $D/units $D/known-test-failures $T/ks/; cp $D/setup-pg.sh $T/ks/bin/; : > $T/log; }
pack() { rm -rf $T/pkg/x; mkdir -p $T/pkg/x; cp -r $D $T/pkg/x/deploy; eval "$1"; tar -C $T/pkg -czf $T/port.tgz x; }
lib() { sed -e '/^case "${1:-}" in/,$d' -e "s#B=/srv/keystone;#B=$T/ks;#" -e "s#/etc/systemd/system/#$T/sys/#g" -e "s#/run/keystone-port#$T/new#" -e 's#exec $B/bin/update.sh release "$@"#echo HANDED-OVER; exit 0#' $D/bin/update.sh > $T/lib.sh; }
go() { ( PATH=$T/stub:$PATH; export PORT_SRC=file://$T/port.tgz; . $T/lib.sh; eval "healthy() { $1; }; wait_idle() { :; }"; scripts; echo "continued with the old updater" ) 2>&1; echo "   restarts: $(grep -c 'restart keystone$' $T/log) skip: $(cat $T/ks/update-skip 2>/dev/null)"; }
lib
echo "1 unchanged";              fresh; pack true; go true
echo "2 file dropped upstream";  fresh; pack 'rm $T/pkg/x/deploy/bin/clock.sh'; go true
echo "3 new clock.sh";           fresh; pack 'echo "# v2" >> $T/pkg/x/deploy/bin/clock.sh'; go true; tail -1 $T/ks/bin/clock.sh; go true
echo "4 syntax error";           fresh; pack 'echo "if" >> $T/pkg/x/deploy/bin/run.sh'; go true; cmp $D/bin/run.sh $T/ks/bin/run.sh && echo "   kept"
echo "5 new scripts break it";   fresh; pack 'echo "# bad" >> $T/pkg/x/deploy/bin/run.sh'; go 'hc=$((${hc:-0}+1)); [ $hc != 2 ]'; cmp $D/bin/run.sh $T/ks/bin/run.sh && echo "   restored"; go true
echo "6 no download";            fresh; rm $T/port.tgz; go true
echo "7 incomplete";             fresh; mkdir -p $T/pkg/x; pack 'rm -r $T/pkg/x/deploy/units'; go true
rm -rf $T
