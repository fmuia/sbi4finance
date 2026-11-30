#!/bin/bash
# A job runner for the misspecification study, for a machine that stays on unattended.
#
# It runs job files dropped into $Q/pending, oldest first, up to SLOTS at a time, until HOURS have passed.
# A job file holds one command per line. Only two kinds of line are accepted:
#   git pull                                   update this clone from its remote (fast-forward only)
#   scripts/<allowed script>.py <arguments>    run with the locked core-reference environment
# Allowed scripts are the misspecification_* scripts of lab/scripts. Arguments may use only letters, digits
# and the characters _ = . / : , + - and spaces, so no shell syntax can reach the command line.
# A job stops at its first failing line and moves to $Q/failed; otherwise it moves to $Q/done.
#
# Run from lab/:   Q=<queue directory> HOURS=6 SLOTS=3 caffeinate -i bash scripts/misspecification_queue.sh
set -u
Q=${Q:?set Q to the queue directory}
HOURS=${HOURS:-6}
SLOTS=${SLOTS:-3}
NICE=${NICE:-10}
export PYTHONPATH=$PWD
mkdir -p "$Q/pending" "$Q/running" "$Q/done" "$Q/failed" "$Q/logs"
END=$(( $(date +%s) + HOURS * 3600 ))
ALLOWED='^scripts/misspecification_[a-z_]+\.py( [A-Za-z0-9_=./:,+-]+)*$'

run_job() {
  local name=$1 file="$Q/running/$1.job" log="$Q/logs/$1.log"
  echo "=== $(date '+%F %T') start $name" >> "$log"
  local status=0
  while IFS= read -r line || [ -n "$line" ]; do
    [ -z "$line" ] && continue
    echo "=== $(date '+%T') $line" >> "$log"
    if [ "$line" = "git pull" ]; then
      git -C .. pull --ff-only >> "$log" 2>&1 || { status=$?; break; }
    elif [[ "$line" =~ $ALLOWED ]]; then
      # shellcheck disable=SC2086
      nice -n "$NICE" pixi run --locked -e core-reference python $line >> "$log" 2>&1 || { status=$?; break; }
    else
      echo "rejected line: $line" >> "$log"
      status=97
      break
    fi
  done < "$file"
  echo "=== $(date '+%F %T') end $name (exit $status)" >> "$log"
  if [ "$status" -eq 0 ]; then mv "$file" "$Q/done/"; else mv "$file" "$Q/failed/"; fi
}

echo "queue: $Q  slots: $SLOTS  until: $(date -r $END 2>/dev/null || date -d @$END)"
while [ "$(date +%s)" -lt "$END" ]; do
  running=$(jobs -rp | wc -l | tr -d ' ')
  next=$(ls "$Q/pending/"*.job 2>/dev/null | sort | head -1)
  if [ -n "$next" ] && [ "$running" -lt "$SLOTS" ]; then
    name=$(basename "$next" .job)
    mv "$next" "$Q/running/$name.job"
    run_job "$name" &
    sleep 2
  else
    sleep 15
  fi
done
wait
echo "queue stopped at $(date '+%F %T')"
