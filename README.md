# Can a drafter learn from its own draft?

Shrinav Loka and Frank. Speculative decoding on Qwen3-4B with the DFlash block drafter, on one RTX A5000.

Speculative decoding lets a small drafter guess a block of tokens that the large target model checks in one pass. This project asked what a second drafting pass in the same round really adds, and whether anything cheaper gets the same gain.

## Where the project stands (November 30, 2026)

The answer, in short: a second draft helps because it hands the target one more candidate token at the place where the first draft breaks. The new ending it writes after that token is bad, because the target's hidden states for the new tokens do not exist yet in that round, and no second pass we built (untrained, with predicted states, one to four layers of the drafter, or D2SD's separately retrained drafter) pays for its time against DDTree, a free tree built from the first draft's own scores. What does pay is a small network that rescores that tree with no second pass, told whether the token before each place was the first draft's own first choice. On 40 standard benchmark prompts it is 28.8% faster than the plain draft against 15.2% for DDTree and 25.0% for DForkTree's count table (scoring recorded as a CUDA graph); on 30 long thinking answers, 32.9% against 25.0% and 30.7% (eager).

- [`docs/REPORT_DRAFT.md`](docs/REPORT_DRAFT.md): the report, ten experiments in order.
- [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md): for each experiment of the report, the script, the jobs, the weights and the numbers, and a map of the repository.
- [`docs/PROJECT_RECORD.md`](docs/PROJECT_RECORD.md): the full record of every experiment since September with setup, inputs, metric, timing and evidence, the literature readings, and the proposals not run.

The earlier write-ups (`docs/DIRECTION.md`, `docs/WHY_A_SECOND_DRAFT_HELPS.md`, `docs/SECOND_RUN_RESTART.md`, `docs/SECOND_DRAFTER_RESEARCH.md`, `docs/LEARNING_DURING_THE_ANSWER.md`) are the working notes of each stage and are kept as they were written; where a number there differs from the record, the record is the one reconciled.

## What's here

| Folder | Contents |
|---|---|
| [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) | The experiments of the report and where each one's code, jobs and results are. |
| [`docs/DIRECTION.md`](docs/DIRECTION.md) | The working plan as of mid November. |
| [`docs/WHY_A_SECOND_DRAFT_HELPS.md`](docs/WHY_A_SECOND_DRAFT_HELPS.md) | The controlled study of why a second draft helps. |
| [`docs/LEARNING_DURING_THE_ANSWER.md`](docs/LEARNING_DURING_THE_ANSWER.md) | Long answers: learning during the answer, weights taught ahead of time, sharper attention, the window. |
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
