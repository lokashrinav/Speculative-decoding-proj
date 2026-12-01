#!/bin/bash -l
#SBATCH --partition=class
#SBATCH --account=class
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32gb
#SBATCH --time=04:00:00
# Matched-budget version of cmp2-tree. Every tree row has 63 verified nodes at most: the second drafter's rows are
# made first and DDTree is built with 63 less the nodes they add, so they take the place of DDTree's least likely
# nodes (treeBm_..., dflash/redraft.py: TreeWithRestarts.total). Same 8 long answers as speed2-d2sd, cmp1, cmp2:
# plain; DDTree 63; DDTree 63 matched + the retrained D2SD second drafter (branches4@drafter-opd-d2sd); + the
# one-layer second drafter writing new tokens (warm-opd-r1, warm-opd-w1); + the untrained whole drafter (restart4n);
# the count table (graphed, 63); the flag network (graphed, 63). Logged per setting: verified nodes, rounds, and
# the seconds of the first draft, the tree, the second drafter, the target's check, and every round.
ENV="$HOME/specdec-env"
CODE="/tmp/specdec-code-$USER/$JOB_NAME-$SLURM_JOB_ID"
export HF_HOME="$HOME/hf-cache" TOKENIZERS_PARALLELISM=false
module load Python3/3.12.3 >/dev/null 2>&1 || true
mkdir -p "$CODE" && ( set -o pipefail; git -C "$HOME/specdec-runner" archive HEAD dflash nexus tests \
  | tar -x -C "$CODE" --exclude='nexus/results' --exclude='nexus/logs' --exclude='nexus/status' ) || exit 1
source "$ENV/bin/activate" || exit 1
cd "$CODE" || exit 1
export PYTHONPATH="$CODE"
git -C "$HOME/specdec-runner" rev-parse HEAD > "$RESULTS_DIR/code_commit.txt"
ls -la "$HOME"/specdec-ckpt/warm-opd-*.pt > "$RESULTS_DIR/warm_files.txt" 2>&1
SMALL=""
for name in r1 w1; do
  [ -f "$HOME/specdec-ckpt/warm-opd-$name.pt" ] && SMALL="$SMALL,plain+tree63m_restart4n~opd-$name"
done
python nexus/live_speed.py --draft opd --data-dir "$HOME/specdec-data/long1" --results-dir "$RESULTS_DIR" --part validation --rank 16 --min-tokens 2000 --max-answers 8 --max-hours 3.7 \
  --count-data "$HOME/specdec-data/think1" \
  --settings "plain,plain+tree63,plain+tree63m_branches4@drafter-opd-d2sd$SMALL,plain+tree63m_restart4n,plain+gctree63,plain+gptree63@opd-p2s" \
  > /dev/null 2> "$HOME/specdec-slurm/$JOB_NAME.err"
echo "exit $?" > "$RESULTS_DIR/exit.txt"
grep -E "Error|Traceback" -A14 "$HOME/specdec-slurm/$JOB_NAME.err" | tail -c 4000 > "$RESULTS_DIR/messages.txt"
