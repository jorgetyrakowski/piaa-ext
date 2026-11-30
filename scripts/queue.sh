#!/bin/bash
# Serial job queue. Each job = an executable jobs/pending/<NN_name>.sh, run in name order, ONE at a time,
# inside its own systemd user scope with a hard memory cap, so an OOM kills only that job (not tmux/Claude).
# Results: jobs/done/ or jobs/failed/, log in logs/jobs/<name>.log.  Stop: touch jobs/STOP
cd "$(dirname "$0")/.."
MEM=${JOB_MEM:-9G}
while [ ! -f jobs/STOP ]; do
  j=$(ls jobs/pending/*.sh 2>/dev/null | sort | head -1)
  if [ -z "$j" ]; then sleep 30; continue; fi
  n=$(basename "$j" .sh)
  echo "$(date '+%F %T') START $n" >> logs/jobs/queue.log
  systemd-run --user --scope --quiet -p MemoryMax=$MEM -p MemorySwapMax=1G \
      env TQDM_DISABLE=1 bash "$j" > "logs/jobs/$n.log" 2>&1
  rc=$?
  if [ $rc -eq 0 ]; then mv "$j" jobs/done/; else mv "$j" jobs/failed/; fi
  echo "$(date '+%F %T') END   $n rc=$rc" >> logs/jobs/queue.log
done
