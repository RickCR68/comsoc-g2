#!/bin/sh
# Start this machine's pieces of the full SA (configs/sa_full.toml) as a user service that keeps the machine awake.
#   sh configs/sa_full_shards.sh i5|flex|rog
# The split follows each machine's time on the benchmark in sa_full.toml (i5 187 s on 4 workers,
# flex 147 s on 6, rog 210 s on 4): run each with the workers it was timed on.
#   progress: tail -c 120 results/raw/sa_full_shard.log
#   stop:     systemctl --user stop sa-full-<machine> (a restart reads every saved trial back)
# When done, copy results/raw/sa/sa_full_trials.jsonl to the i5 as sa_full_trials.<machine>.jsonl.
set -e
case "$1" in
    i5) workers=4; pieces=1,4,7,10 ;;
    flex) workers=6; pieces=2,3,5,6,8 ;;
    rog) workers=4; pieces=9,11,12 ;;
    *) echo "usage: sh configs/sa_full_shards.sh i5|flex|rog" >&2; exit 1 ;;
esac
mkdir -p results/raw  # git-ignored, so a fresh clone lacks it; the log goes there
systemctl --user reset-failed "sa-full-$1" 2>/dev/null || true  # a failed earlier start keeps the name taken
systemd-run --user --unit="sa-full-$1" --working-directory="$PWD" \
    systemd-inhibit --what=sleep:idle:handle-lid-switch --who=comsoc --why="SA pieces $pieces/12" \
    sh -c "$(command -v uv) run python -m wnv.study.sensitivity configs/sa_full.toml --workers $workers --shard $pieces/12 > results/raw/sa_full_shard.log 2>&1"
echo "started sa-full-$1: pieces $pieces of 12 on $workers workers"
