# Can a drafter learn from its own draft?

Shrinav Loka and Frank. Speculative decoding on Qwen3-4B with the DFlash block drafter, on one RTX A5000.

Speculative decoding lets a small drafter guess a block of tokens that the large target model checks in one pass. This project asked what a second drafting pass in the same round really adds, and whether anything cheaper gets the same gain.

## Results

A second draft helps because it gives the target one more candidate token at the place where the first draft breaks. The new tokens it writes after that candidate are weak, because the target's hidden states for them do not exist yet in that round. No second pass we built paid for its time against DDTree, a free tree built from the first draft's own scores. That includes an untrained pass, a pass with predicted states, one to four layers of the drafter, and D2SD's retrained second drafter.

What did pay is a small network that rescores DDTree's candidates without a second pass. It is told whether the token before each place was the first draft's own first choice. Speed over the plain draft:

| Method | 40 benchmark prompts (CUDA graph) | 30 long thinking answers (eager) |
|---|---|---|
| DDTree | +15.2% | +25.0% |
| Count table (DForkTree) | +25.0% | +30.7% |
| Small network with the flag | +28.8% | +32.9% |

## DLayer: a one-layer second drafter

DLayer is the cheapest second drafter we built. It is a LoRA-tuned copy of the drafter's last layer that restarts at the four likeliest breaks and reuses what the first pass computed, so its pass costs about 5 to 7 ms a round. On 12 validation answers it gets most of the whole drafter's restart quality without the target's states (0.86 of the next 3 tokens right, against 0.75 for the frozen whole drafter).

In real decoding on 8 long answers (record C21), DLayer is 4.3% faster than the plain draft on its own. Inside DDTree's 63-node budget it is 8.5% faster, while DDTree alone is 22.4% faster, because its branches are worth fewer tokens than the DDTree nodes they replace. `nexus/demo_round.py` prints one real round of DLayer drafting in words (`nexus/results/demo-round/demo.txt`).

## Where to read more

- [`docs/REPORT_DRAFT.md`](docs/REPORT_DRAFT.md) is the report, with ten experiments in order.
- [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) gives the script, jobs, weights and numbers for each experiment, and a map of the repository.
- [`docs/PROJECT_RECORD.md`](docs/PROJECT_RECORD.md) is the full record of every experiment since September. Where a number elsewhere differs from it, the record is the reconciled one.
- `docs/notes/` holds the working notes from each stage of the project, kept as they were written.

## What's here

| Folder | Contents |
|---|---|
| [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) | The experiments of the report and where each one's code, jobs and results are. |
| `docs/notes/` | Working notes from each stage: the November plan, why a second draft helps, the second run, learning during the answer. |
| `nexus/` | Everything that runs on the class GPU cluster: the runner (`runner.sh`), one job file per experiment in `queue/`, results in `results/`, and one script per kind of experiment (see `docs/EXPERIMENTS.md`). |
| [`dflash/`](dflash/README.md) | The DFlash drafter we build on, real decoding with alternative drafts (`redraft.py`), the replay (`replay.py`), plus Frank's token-only secondary drafter. Install and usage notes there. |
| [`editor-experiment/`](editor-experiment/README.md) | The earlier experiment: a 3M-parameter editor trained to imitate a full second drafting pass. |
| [`results/`](results/SUMMARY.md) | One-page summary of everything tried up to early November, the D2SD paper note, and the run write-ups behind the numbers. |
| `docs/`, `.tours/` | Code tours for reading DFlash. |

## Earlier results (September and October, Qwen3-4B)

| | Extra accepted positions | Extra round cost |
|---|---|---|
| Full second drafting pass | +10.2% | about +30% |
| Best 3M editor | +3.7% | +5% to +6% |

The editor needed about +6% to break even and did not reach it. The second drafter repairs 79 and damages 33 blocks on its training prompts, but 35 and 41 on unseen prompts, so the editor is imitating prompt-specific repairs. A free 24-node tree from the drafter's own scores beats every editor.

## Setup

```
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -e '.[local]'
```

Checkpoints: `Qwen/Qwen3-4B`, `z-lab/Qwen3-4B-DFlash-b16` and `bingyang-lei/Qwen3-4B-Thinking-Draft-OPD`. The editor experiment needs a 24 GB GPU. Upstream DFlash is MIT licensed; see [`LICENSE`](LICENSE).
