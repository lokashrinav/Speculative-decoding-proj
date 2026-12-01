#!/bin/bash -l
#SBATCH --partition=class
#SBATCH --account=class
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32gb
#SBATCH --time=04:00:00
# The one-layer second drafter of November 18 (warm-opd-r1: one layer of Draft-OPD trained to restart at a break
# and write the tokens after it, reading the tokens; warm-opd-w1: the same, given the restart's first token only)
# run as a REAL second drafter in real decoding: at the four likely breaks it restarts from the drafter's second
# choice and writes new tokens through the one layer, no predicted states (+restart4n~NAME). Matched on the same 8
# long answers as speed2-d2sd: plain; the whole drafter restarting the same way (+restart4n); the drafter run again
# at the four breaks (+redraft4); the D2SD second drafter (+branches4@drafter-opd-d2sd); DDTree; the flag network
# graphed. The same text in every row.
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
  [ -f "$HOME/specdec-ckpt/warm-opd-$name.pt" ] && SMALL="$SMALL,plain+restart4n~opd-$name"
done
python nexus/live_speed.py --draft opd --data-dir "$HOME/specdec-data/long1" --results-dir "$RESULTS_DIR" --part validation --rank 16 --min-tokens 2000 --max-answers 8 --max-hours 3.7 \
  --count-data "$HOME/specdec-data/think1" \
  --settings "plain$SMALL,plain+restart4n,plain+redraft4,plain+branches4@drafter-opd-d2sd,plain+tree63,plain+gptree63@opd-p2s" \
  > /dev/null 2> "$HOME/specdec-slurm/$JOB_NAME.err"
echo "exit $?" > "$RESULTS_DIR/exit.txt"
grep -E "Error|Traceback" -A14 "$HOME/specdec-slurm/$JOB_NAME.err" | tail -c 4000 > "$RESULTS_DIR/messages.txt"
