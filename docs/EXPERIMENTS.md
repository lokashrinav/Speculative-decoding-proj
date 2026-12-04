# The experiments of the report, and where each one lives in this repository

This file follows the numbering of the December 3 report (`docs/REPORT_DRAFT.md`). For every
experiment it names the question, the script that ran it, the jobs (each job is one file in
`nexus/queue/` and one folder of the same name in `nexus/results/`), the saved weights, and the
numbers the report uses. The full record with setups, inputs, metrics and timings is
`docs/PROJECT_RECORD.md`; the letters in brackets (A1, B2, C3 ...) point into it.

Setup for everything: target Qwen/Qwen3-4B, greedy, lossless; drafters
`z-lab/Qwen3-4B-DFlash-b16` ("public") and `bingyang-lei/Qwen3-4B-Thinking-Draft-OPD`
("Draft-OPD"); one RTX A5000 on the UMIACS Nexus cluster. Jobs are run by `nexus/runner.sh`,
which polls this branch and submits every new `.sbatch` file in `nexus/queue/`. The data
(`~/specdec-data/long1`, `~/specdec-data/think1`) and the weights (`~/specdec-ckpt/`) live only on
the cluster.

## How the code is laid out

`dflash/` is the library: the drafter and target wrappers, the draft trees (`dflash/redraft.py`
holds DDTree as `DraftTree`, the count table and the pair-network tree as `CountTree`, the
second-pass tree `SecondTree`, the restarts `Restarts`, and `OracleBranches`), the pair network (`dflash/pair_scores.py`), the restart layers and the
predictor (`dflash/restart_layers.py`, `dflash/stand_in.py`), and the replay (`dflash/replay.py`) that runs any method over an answer the target
already wrote.

`nexus/` is everything that runs on the cluster: the runner, the job files in `queue/`, the
results in `results/`, and one script per kind of experiment, listed below.

`tests/` is the test suite (`tests/test_restart.py` holds the tests for everything from Experiment
2 onward). `editor-experiment/` and `results/SUMMARY.md` are the September and October work on
Modal that came before the class project took its present form (A1 to A5 in the record).

The scripts, by what they do:

- `nexus/gen_data.py`, `nexus/gen_text.py`: write the target's answers (the data sets `long1` and
  `think1`).
- `nexus/live_speed.py`: real decoding, wall-clock, every method writing the same text; `--bench`
  runs the 40 standard-benchmark prompts.
- `nexus/redraft_long.py`: replay of a method over stored answers, tokens a round (no timing).
- `nexus/restart_probe.py`: the restart at a break with nothing, predicted, or real hidden states.
- `nexus/trace_trees.py`: builds every tree on the same rounds and records why each one stops.
- `nexus/train_restart.py`: the predictor of the missing hidden states.
- `nexus/train_second.py`, `nexus/train_every.py`: one, two or four layers of the drafter trained
  as a second pass.
- `nexus/build_bigram.py`: the count table (DForkTree's scores).
- `nexus/train_pairs.py`: the pair network, with or without the flag, the ablations, the teacher
  mixing, and the staleness gate.
- `nexus/early_readout.py`, `nexus/branch_cost.py`: the two zero-training checks of branching
  inside the drafter.
- `nexus/train_loop.py`: D2SD and D-Loop retraining from their papers.
- `nexus/bench_redraft.py`, `nexus/cost_check.py`, `nexus/time_check.py`: timing of the parts of
  a round.

## Before Experiment 1: the free second run and the published numbers

Question: what does running the drafter again at the likely breaks give, untrained?
Script: `nexus/redraft_long.py`. Jobs: `tree-replay-pub-*`, `tree-replay-opd-*`,
`restart-replay-pub-*`, `restart-replay-opd-*`. Numbers: the same drafter again at four likely
breaks, +8.4% tokens a round for about double the drafter's time (public drafter, 50 validation
answers, plain 3.31). Record: B4. The D-Loop and D2SD figures are from their papers (Part D).

## Experiment 1. What is the second run's gain made of?

Question: the new token at the break, or the new ending after it?
Script: `nexus/redraft_long.py` (replay), `nexus/live_speed.py` (real decoding of the swap).
Jobs: `tree-replay-pub-*` and `tree-replay-opd-*` for the swap and the full second run;
`live-swap-pub-0`, `live-swap-opd-0`, `live-swap-opd-1` for the swap in real decoding.
Numbers: plain 3.31; the swap 3.93 (+18.8%, 0.8 ms); the full second run 3.98 (+20.2%, 13.2 ms).
Record: B1, B4, B5. Write-up of the time: `docs/notes/WHY_A_SECOND_DRAFT_HELPS.md`.

## Experiment 2. Does the second run write the ending badly, or is the ending worth little?

Question: what does the restart need?
Script: `nexus/restart_probe.py`. Jobs: `restart-pub-0`, `restart-opd-0` (the E1 study with the
states real, absent, repeated, nearest only, noised), `probe-shift-pub-0`, `probe-shift-opd-0`.
Numbers: tokens only 0.59 (public) / 0.93 (Draft-OPD); with the target's real hidden states
2.17 / 3.65. Record: B2, B3. Write-up of the time: `docs/notes/SECOND_RUN_RESTART.md`.

## Experiment 3. Can a small network predict the missing hidden states?

Question: how much of the gap between no states and real states does a predictor close?
Scripts: `nexus/train_restart.py` (the predictor), `nexus/restart_probe.py` (the probe),
`nexus/live_speed.py` (real decoding of the second run with predicted states, and DDTree).
Jobs: `train-restart-opd-0`, `train-restart-opd-1`, `train-restart-opd-3`, `train-restart-pub-*`
(the predictors; the one the report uses is saved as `~/specdec-ckpt/restart-opd-m0.pt`);
`probe-more-opd-0`, `probe-more-pub-0` (30 answers each); `live-second-opd-0`, `live-tree-opd-0`,
`live-second-pub-0`, `live-tree-pub-0` (real decoding, 16 answers).
Numbers: nothing 0.97, predicted 2.01, real 3.69 (Draft-OPD, 30 answers). Real decoding: plain
4.82 tokens a round, the second run with predicted states 6.24 (+30% tokens, +4% speed), DDTree
6.59 (+26% speed), DDTree with the second run on top 7.14 (+12% speed). Record: B6, B7.

From here on DDTree on Draft-OPD is the baseline and every method is timed against it.

## Experiment 4. Can a second run that costs one layer do the job?

Question: how small can a second pass through the drafter's own layers be?
Scripts: `nexus/train_second.py`, `nexus/train_every.py` (training), `nexus/trace_trees.py`,
`nexus/redraft_long.py`, `nexus/live_speed.py` (measurement).
Jobs: `train-depth2-opd-0`, `train-depth3-opd-0`, `train-depth3b-opd-0`, `train-depth4-opd-0`
(the layers, saved as `opd-e1`, `opd-e2`, `opd-e4`); `ev1-r4` to `ev5-full` (every-node
training); `next1-trace`, `next2-replay`, `next3-speed` (the three measurements of one, two and
four layers against DDTree and the pair network, same answers).
Numbers: fork accuracy 21.0% (first draft), 49.1% (one layer), 55.6% (two), 57.3% (four); replay
8.21 / 8.35 / 8.48 tokens a round (8.71 and 8.98 correcting every node); real speed +21.3% /
+10.7% / −0.6% over plain at 6.9 / 16 / 27 ms a pass; DDTree +21.2% on the same 3 answers.
Record: C1, C5. Write-up of the time: `docs/notes/SECOND_DRAFTER_RESEARCH.md`.

## Experiment 5. What does a pass-free lookup table get?

Question: how far does DForkTree's count table go, built from our training text?
Scripts: `nexus/build_bigram.py` (the counts), `nexus/redraft_long.py`, `nexus/live_speed.py`.
Jobs: `count-tree-opd-0`, `bigram-editor`, and the count-table rows of `next2-replay`,
`next3-speed`, `conf1-speed`, `conf3-bench`.
Numbers: right after a fork 39.5%; replay 8.31 against DDTree 7.56; real speed +28 to +30% over
plain (3 answers), +30.7% on 30 long answers, +20.6% on the 40 benchmark prompts. Record: C2, C10, C14.

## Experiment 6. Can a small pass-free network replace the count table?

Question: can a network learn the correction without a stored text table, and what does it need?
Script: `nexus/train_pairs.py` (training; `--sure` adds the flag, `--sure-inputs` chooses which
numbers), `nexus/redraft_long.py` (replay), `nexus/live_speed.py` (real decoding; `--bench` for
the 40 prompts; the `g` prefix in a method name records the scoring and tree build as a CUDA graph).
Jobs: `pair1-c`, `pair2-n` (`opd-p1`, `opd-p2`, `opd-p2s`, the network without and with the
flag); `abl1-top1`, `abl2-logp`, `abl3-scalar`, `abl4-seed` (the ablation of the three numbers and
a second seed); `conf1-speed` (30 long answers, eager); `conf3-bench` (40 benchmark prompts,
eager); `cost1-search`, `cost2-search` (the CUDA graph, 4 long answers); `zbench-graph` (the
CUDA graph on the 40 benchmark prompts).
Numbers: fork accuracy 42.4% without the flag, 47.5% with it; replay 8.19 and 8.67; ablations
within 0.04 of the flag alone. Real speed on 30 long answers: network +32.9%, count table +30.7%,
DDTree +25.0%. On 40 benchmark prompts, eager: +23.8% / +20.6% / +15.1%; graphed: +28.8% /
+25.0% / +15.2%. The graph brings the scoring from 4.4 to 1.7 ms. Record: C3, C7, C8, C10, C14, C20.

## Experiment 7. Why does the answer's path stop in each tree?

Question: at every stop, which of five causes?
Script: `nexus/trace_trees.py`. Jobs: `next1-trace` (DDTree, the network with and without the
flag, the four-layer second run, on the same 7,900 rounds of 8 answers), `diag1-trace`,
`diag5-rows`, `diag6-rank` (where the missing token sits in the first draft's ranking).
Numbers: for the flagged network, block end 11.9%, not a candidate 12.1%, budget elsewhere 12.5%,
ranked 2 to 4 38.6%, ranked 5 or lower 24.9%; the network keeps 78% of the four-layer run's gain
over DDTree. Record: C4, C17.

## Experiment 8. Can the small network distill what the four-layer second run knows?

Question: ordering or strength, and does a teacher help?
Scripts: `nexus/trace_trees.py` (the swap of orderings and strengths, `SecondTree.mix`),
`nexus/train_pairs.py --teacher opd-e4 --teacher-weight` (distillation).
Jobs: `swap1-order`; `dist1-a25`, `dist2-a50`, `dist3-a100`.
Numbers: teacher ordering with the network's strengths 8.69, the network's ordering with the
teacher's strengths 8.52, against 8.67; distillation at weights 0.25 / 0.5 / 1.0 gives 8.70 /
8.67 / 8.51 against 8.67 and 8.70 for two seeds without it. Record: C12, C15.

## Experiment 9. Can the drafter branch inside its own first pass?

Question: three checks before any training: can an early layer read alternatives, what do the
extra rows cost, and what is the ceiling with perfect continuations?
Scripts: `nexus/early_readout.py`, `nexus/branch_cost.py`, `nexus/trace_trees.py` with
`OracleBranches`. Jobs: `probe1-readout`, `probe2-cost`, `oracle3-branches`, `oracle4-sweep`
(`oracle1` and `oracle2` died on bugs, fixed).
Numbers: layer 3 of 5 gets 1.5 chain tokens right against 5.3 at the end; the extra positions
cost about 3 ms; the oracle with four 3-token branches inside the budget lifts DDTree from 7.57
to 8.27, below the network's 8.67. Record: C9, C11, C13.

## Experiment 10. Does a separately retrained second drafter (D2SD) beat the pass-free network?

Question: the published recipe on our target.
Scripts: `nexus/train_loop.py --recipe d2sd` (training; `--recipe dloop` for D-Loop, which did not
fit in 24 GB), `nexus/restart_probe.py`, `nexus/redraft_long.py`, `nexus/live_speed.py`.
Jobs: `loop1-d2sd`, `loop4-d2sd`, `loop6-d2sd` (training, 3.68 hours after a resume; the
D-Loop attempts `loop2-dloop`, `loop3-dloop`, `loop5-dloop` ran out of memory); `d2sd1-probe`,
`speed2-d2sd`.
Numbers: on 7 long answers the D2SD second drafter accepts 7.19 tokens a round (+22% over plain
5.88) but its pass costs 14 ms and it is +0.7% in speed; DDTree +21.3%, the graphed count table
+32.3%, the graphed network +36.3% on the same answers. Record: C16.

## After the ten experiments: the three checks the report lists as pending, now done

The staleness gate: `stale1-branch` (`nexus/train_pairs.py --branch`), 8.72 tokens a round
against 8.67 and 8.70 for two seeds of the flag network, budget stops unchanged; no gain (C19).
Where the missing tokens sit: `diag6-rank`, 55% ranked 33 to 64, 24% at 65 to 128, 19% deeper
(C17). The 127-node tree: `cost3-tree127`, +3 to 6% tokens for +13 to 17 ms a round; loses (C18).

## Work in the repository that the report does not use

Learning during the answer and the long-text window (`nexus/adapt_drafter.py`,
`nexus/online_bank.py`, `nexus/train_adapter.py`; jobs `adapt-*`, `amount2-*`, `kinds2-*`,
`online-bank2-*`, `lora-offline-*`, `sharp-*`, `burst-*`, `cheap-*`, `tune32-*`, `val32-*`): a
line closed in mid November, written up in `docs/notes/LEARNING_DURING_THE_ANSWER.md` (record B8).

The gate on when to run a second pass (`nexus/gate_pipeline.py`, `nexus/fit_gate.py`; jobs
`gate-*`): superseded by the trees.

The editor of October (`nexus/train_editor.py`, `nexus/train_pair_editor.py`,
`editor-experiment/`; jobs `editor-*`, `pair-editor-*`): the 3M-parameter student of a trained
second drafter, record A5.

Data generation and the standard benchmarks (`gen-data-*`, `gen-think-*`, `gen2-*`,
`bench-*`, `baseline-*`, `long-*`, `opd-eval-*`): the answers and prompt sets everything above
reads.
