#!/bin/bash -l
#SBATCH --partition=class
#SBATCH --account=class
#SBATCH --qos=default
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32gb
#SBATCH --time=04:00:00
# Fair version of cmp1-small. There the second drafters sat on the plain draft while DDTree and the flag network
# had a 63-node tree, so they offered 4 alternatives against a whole tree. Here each second drafter runs ON TOP OF
# DDTree's 63-node tree, in the same check (+tree63_restart4n~NAME: the one-layer drafter writes new tokens at the
# four likely breaks; +tree63_restart4n: the whole drafter does), against DDTree alone and the flag network, on the
# same 8 long answers. Does a second drafter add anything to a tree?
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
  [ -f "$HOME/specdec-ckpt/warm-opd-$name.pt" ] && SMALL="$SMALL,plain+tree63_restart4n~opd-$name"
done
python nexus/live_speed.py --draft opd --data-dir "$HOME/specdec-data/long1" --results-dir "$RESULTS_DIR" --part validation --rank 16 --min-tokens 2000 --max-answers 8 --max-hours 3.7 \
  --count-data "$HOME/specdec-data/think1" \
  --settings "plain,plain+tree63$SMALL,plain+tree63_restart4n,plain+gptree63@opd-p2s" \
  > /dev/null 2> "$HOME/specdec-slurm/$JOB_NAME.err"
echo "exit $?" > "$RESULTS_DIR/exit.txt"
grep -E "Error|Traceback" -A14 "$HOME/specdec-slurm/$JOB_NAME.err" | tail -c 4000 > "$RESULTS_DIR/messages.txt"
