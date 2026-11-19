#!/usr/bin/env bash
# Overnight queue for role B: every model on dev and test, most important first.
#
#     tmux new -s runs
#     bash scripts/run_all.sh          # then Ctrl-b d to leave it running
#
# Each run resumes where it stopped, so the script can be started again on any evening (or after
# a crash or reboot) and only does what is left. Finished runs are scored automatically.
# Progress:  tail -f logs/queue.log      or      python -m pipeline.progress
set -u
cd "$(dirname "$0")/.."
source scripts/paniikki_env.sh
mkdir -p logs

JOBS=(
  "run_ctc wav2vec2-large"     # first: the LM experiment needs its cached log-probs
  "run_whisper large-v3"       # with small: the core model comparison
  "run_whisper small"
  "run_ctc mms-1b-all"
  "run_whisper medium"         # medium, base, tiny: the scale figure (cut these first if time runs out)
  "run_whisper base"
  "run_whisper tiny"
)
SPLITS=(dev test)
TRIES="${TRIES:-3}"            # a failed run is retried (it resumes), then the queue moves on
RETRY_WAIT="${RETRY_WAIT:-60}"

note() { echo "$(date '+%F %T')  $*" | tee -a logs/queue.log; }

note "queue started on $(hostname)"
for job in "${JOBS[@]}"; do
  read -r runner model <<< "$job"
  name="$model"
  [ "$runner" = run_whisper ] && name="whisper-$model"
  done_splits=0
  for split in "${SPLITS[@]}"; do
    ok=0
    for try in $(seq 1 "$TRIES"); do
      note "start   $name $split (try $try)"
      if python -m "pipeline.$runner" "$model" "$split" >> "logs/$name.$split.log" 2>&1; then
        ok=1
        break
      fi
      note "FAILED  $name $split (try $try): see logs/$name.$split.log"
      sleep "$RETRY_WAIT"
    done
    if [ "$ok" = 1 ] && python -m pipeline.score "$name" "$split" >> logs/scores.log 2>&1; then
      note "scored  $(tail -n 1 logs/scores.log)"
      done_splits=$((done_splits + 1))
    fi
  done
  if [ "$done_splits" = 2 ]; then
    python -m pipeline.aggregate "$name" all >> logs/scores.log 2>&1 && note "groups  $name: scores/$name.all.groups.csv"
  fi
done
note "queue finished"
