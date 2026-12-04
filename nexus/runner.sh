#!/bin/bash
# Nexus job runner. Runs in tmux on a Nexus submission node.
# Once a minute it pulls the nexus-jobs branch, submits any new nexus/queue/*.sbatch
# file with sbatch, and pushes job status, log tails and small result files back.
# It commits only when a job is submitted or a job changes state, and otherwise at most
# once every six hours, so the history records events rather than a clock.
# Stop it by pushing a file named nexus/STOP, or with: tmux kill-session -t specdec
#
# A job file may name jobs that must have ended before it starts, on a line such as
#   #DEPENDS: collect-0 collect-1
# The runner then waits until those are submitted and passes their job numbers to sbatch.
# When this script itself changes on the branch, the runner starts itself again with the new version.
BRANCH=nexus-jobs
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
git config user.name "Shrinav Loka"
git config user.email "108443554+lokashrinav@users.noreply.github.com"
# A connection to GitHub that goes quiet must not block the loop: ssh gives up after a
# minute without an answer, and no pull or push may take longer than five minutes.
export GIT_SSH_COMMAND="ssh -o ServerAliveInterval=20 -o ServerAliveCountMax=3 -o ConnectTimeout=20"
NET="timeout -k 10 300"
LOGDIR="$HOME/specdec-slurm"
mkdir -p nexus/status nexus/logs nexus/results "$LOGDIR"
SELF="$(readlink -f "$0")"
SELF_SUM=$(md5sum "$SELF" | cut -d" " -f1)
tick=0
last_commit_tick=0
# Start from the states already on record, so a restart does not count every old job as a change.
last_states=$(awk '{print $2, $3}' nexus/status/sacct.txt 2>/dev/null | sort)
while true; do
  # A lock left behind by an interrupted git command would block every later one: set it aside.
  for lock in .git/index.lock .git/shallow.lock; do
    if [ -e "$lock" ] && [ -n "$(find "$lock" -mmin +5 2>/dev/null)" ]; then mv "$lock" "$lock.stale.$(date +%s)"; fi
  done
  # Fetch first; if the branch on GitHub no longer contains this clone's HEAD (its history was
  # rewritten), move the clone onto it rather than rebasing thousands of old commits.
  if $NET git fetch -q origin "$BRANCH"; then
    if git merge-base --is-ancestor HEAD "origin/$BRANCH" || git merge-base --is-ancestor "origin/$BRANCH" HEAD; then
      $NET git pull -q --rebase --autostash origin "$BRANCH" || { git rebase --abort 2>/dev/null; }
    else
      git rebase --abort 2>/dev/null; git stash -q 2>/dev/null
      git reset -q --hard "origin/$BRANCH" && echo "$(date -u +%FT%TZ) moved onto the rewritten branch"
    fi
  fi
  if [ -f nexus/STOP ]; then echo "STOP file found, exiting"; exit 0; fi
  if [ "$(md5sum "$SELF" | cut -d" " -f1)" != "$SELF_SUM" ]; then
    echo "$(date -u +%FT%TZ) the runner script changed: starting the new version"
    exec bash "$SELF"
  fi
  submitted=0
  new_jobs=""
  for f in nexus/queue/*.sbatch; do
    [ -e "$f" ] || continue
    name=$(basename "$f" .sbatch)
    [ -e "nexus/status/$name.jobid" ] && continue
    after=""
    waiting=0
    for needed in $(sed -n 's/^#DEPENDS:[[:space:]]*//p' "$f" | head -1); do
      id=$(head -1 "nexus/status/$needed.jobid" 2>/dev/null)
      id=${id%%;*}
      case "$id" in ""|*[!0-9]*) waiting=1 ;; *) after="$after:$id" ;; esac
    done
    [ "$waiting" = 1 ] && continue    # a job it depends on has no job number yet: look again next minute
    [ -n "$after" ] && after="--dependency=afterany$after"
    mkdir -p "nexus/results/$name"
    timeout -k 5 120 sbatch --parsable $after --job-name="$name" --output="$LOGDIR/$name.log" \
      --export=ALL,JOB_NAME="$name",RESULTS_DIR="$PWD/nexus/results/$name" "$f" \
      > "nexus/status/$name.jobid" 2>&1
    if [ $? = 124 ]; then   # sbatch gave no answer: try this file again next minute
      mv "nexus/status/$name.jobid" "nexus/status/$name.jobid.noanswer.$(date +%s)"
      continue
    fi
    submitted=1
    new_jobs="$new_jobs $name"
  done
  # Look at the jobs every 5 minutes, or right away after a new submission.
  if [ "$submitted" = 1 ] || [ $((tick % 5)) = 0 ]; then
    # The Slurm commands can hang when the controller is busy; a hang must not stop the loop.
    timeout -k 5 60 squeue -u "$USER" -o "%i %j %T %M %l %R" > nexus/status/squeue.txt 2>&1 \
      || echo "squeue gave no answer at $(date -u +%FT%TZ)" >> nexus/status/squeue.txt
    timeout -k 5 60 sacct -u "$USER" -S now-3days -X -n -o JobID,JobName%30,State,Elapsed,ExitCode > nexus/status/sacct.txt.new 2>&1 \
      && mv nexus/status/sacct.txt.new nexus/status/sacct.txt
    # The heartbeat stays on the cluster (restart.sh reads it); it is not committed.
    date -u +%FT%TZ > nexus/status/heartbeat.txt
    hostname >> nexus/status/heartbeat.txt
    # Each job's name and state, without the elapsed time, to see when a job starts or ends.
    states=$(awk '{print $2, $3}' nexus/status/sacct.txt 2>/dev/null | sort)
    changed=$(comm -13 <(echo "$last_states") <(echo "$states") | tr '\n' ',' | sed 's/,$//; s/,/, /g' | cut -c1-200)
    if [ "$submitted" = 1 ] || [ -n "$changed" ] || [ $((tick - last_commit_tick)) -ge 360 ]; then
      for l in "$LOGDIR"/*.log; do
        [ -e "$l" ] && tail -c 20000 "$l" > "nexus/logs/$(basename "$l")"
      done
      git add -A nexus/status nexus/logs
      # Result files are added in small groups: a file that a job replaces at that moment must not stop the others.
      find nexus/results -type f -size -1000k ! -name "*.tmp" -print0 | xargs -0 -r -n 20 git add 2>/dev/null
      if [ "$submitted" = 1 ]; then msg="Submit${new_jobs}"
      elif [ -n "$changed" ]; then msg="Jobs: $changed"
      else msg="Logs and results so far"; fi
      if ! git diff --cached --quiet; then
        git commit -qm "$msg"
        $NET git push -q origin "HEAD:$BRANCH" || echo "$(date -u +%FT%TZ) push failed"
      fi
      last_commit_tick=$tick
      last_states="$states"
    fi
  fi
  tick=$((tick + 1))
  sleep "${RUNNER_SLEEP:-60}"
done
