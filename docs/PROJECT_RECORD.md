# The project in one file: every experiment, its setup, inputs, metric, timing and evidence

Written November 27, 2026. One entry per experiment, in order, each with the same five parts:
setup (checkpoint, thinking mode, GPU, data, split), inputs (what the method really has while
drafting against what an oracle supplied), metric (what was counted, over which rounds), timing
(what was timed, or that nothing was), and evidence (the file or job, the conclusion the numbers
support, and what they leave open). Completed results come first; proposed experiments are in
their own section at the end and are not evidence.

Three things that run through every entry:

- The split. Every saved answer is assigned by a hash of its prompt to train (60%), validation
  (20%) or test (20%) (`nexus/fit_gate.py`, `split_of`). Everything trained in November learned
  from training answers; every November number below is on validation answers, with their count
  stated; the test split has not been used.
- The two drafters. "Public" is `z-lab/Qwen3-4B-DFlash-b16`. "Draft-OPD" is
  `bingyang-lei/Qwen3-4B-Thinking-Draft-OPD`, a drafter post-trained for thinking-mode text.
  The target is always `Qwen/Qwen3-4B`, greedy, lossless.
- The November text. `specdec-data/long1`: answers the target wrote in thinking mode (reasoning
  on) to prompts from AIME (before 2024), MATH level 5, LongWriter and UltraChat, up to 16,384 new
  tokens, decoded one at a time; 366 training answers, 100 validation answers. `think1`: about
  8,000 more answers of the same kinds, up to 3,072 tokens, used only for training and for the
  count table. The class setting the project settled on is plain (non-thinking) mode; the
  November text is thinking-mode text, and no main-table number has yet been rerun on plain-mode
  text. This is an open item, not a result.

---

## Part A. September and October (public drafter, Modal A100, thinking off, GSM8K and UltraChat)

### A1. Train a better drafter (early September)

Setup: public drafter; target in plain mode; A100 on Modal; GSM8K and UltraChat; 64 dev prompts,
32 contexts each; no train/validation split beyond prompts held out from training.
Inputs: everything the drafter has in real drafting; no oracle.
Metric: a reward over fixed contexts (correct positions covered), not speed; original draft
retained in the best-of-two rows.
Timing: not measured.
Evidence: `results/SUMMARY.md`, Phase 1. Draft-OPD scored 13.9% above the base drafter on the
reward (real, not ours). Training on first rejection points: −0.5% to +0.2%, intervals cross zero.
A post-training pilot with verification credit: −6.7%. A full second drafter trained with
feedback: +10.21% kept, against +8.05% for a control without feedback; the feedback is worth
+2.16 points [1.17, 3.18]. Conclusion supported: retraining the drafter on our signal does not
transfer; a trained second drafter is worth about +10% positions. Open: none of this was timed.

### A2. Cheap substitutes and the first tree (September 24 audits)

Setup: as A1.
Inputs: no oracle.
Metric: positions covered on fixed contexts.
Timing: not measured.
Evidence: `results/SUMMARY.md`, Phase 1. Candidate mixing +0.2% on excluded prompts; cached
suffixes, cross-round logit transport (−25%), longer drafts, cheaper tree readout: all closed. A
24-node tree from the first drafter's own scores covered 565 positions against 443, for free, and
beat every substitute. Conclusion: the tree built from the first pass is the thing to build on.

### A3. Where the time goes (mid September; engineering)

Setup: public drafter; H100 (FA3) and A100; SGLang and vLLM.
Inputs: not applicable.
Metric: wall time of the target's check by number of rows.
Timing: measured directly.
Evidence: `experiments/cliff/`, `results/SUMMARY.md`, Phase 2. The check costs by tiles (32 rows
on H100 FA3, 128 on the GEMM); a draft crossing a tile boundary pays a whole tile; NVIDIA had
published the 128-row rule first. CUDA graphs for tree verification gave +25.1% on Modal; never
carried to the Nexus code, which runs eager. Deferred exact verification 1.30× at 89K context,
below the bar. Two results that anticipate Part B: feeding drafted prefix tokens back into the
drafter on Qwen3-8B hurt at its doubtful places (−22% and −35% of the gap), and target features
for that prefix recovered 78 to 84% but need a target pass; staging a block into 2 or 3
conditioned stages gave at most 1.04 to 1.05× tokens per round.

### A4. Conditional redrafting, the class project's first form (September 22 to 29)

Setup: as A1.
Inputs: the second pass reads the anchor, the first token guess, and masks; no oracle.
Metric: positions covered, original kept in best-of-two.
Timing: estimated from pass counts, not measured: even a free second pass would cut time per token
by at most 4.76% in this setting.
Evidence: `results/SUMMARY.md`, Phase 3. Untrained second pass alone −1.42%; best-of-two +5.13%;
trained second drafter with feedback +10.21%. Conclusion: a drafter re-reading its own draft
makes it worse; a separately trained one gives a useful alternative worth about +10%, less than
the pass costs.

### A5. Compress the second pass into a 3M-parameter editor (October 1 to 6)

Setup: public drafter; plain mode; A100; 384 training prompts, 1,152 updates per arm; dev prompts
held out.
Inputs: the editor reads the drafter's saved states; the teacher is a full second pass; no oracle
at use time.
Metric: positions covered on fixed contexts; tree coverage; original kept as fallback for the
teacher row.
Timing: not measured; the bar used was "a 5% round overhead".
Evidence: `results/SUMMARY.md`, Phase 4. Teacher +10.2%. Students +3.0% (correct-token loss),
+3.2% (prefix-weighted), +3.7% (teacher KL); candidate-focused distillation −1.5 points. Tree
coverage: original scores 14.2%, teacher 16.9%, best student 12.6%. The teacher learned its
prompts (repairs/damages 79/33 on training text, 35/41 on dev). A frozen DFlash fed its own
completed draft for ten passes dropped matching positions from 1,504 to 646 at pass 2. Late
October add-ons reached +8.5% (prefix), +10.0% (edit), +7.9% (control) in coverage. Public D2SD
weights on Qwen3-8B, one run of 8 prompts: +5.98% positions [−0.6, +12.7]. Conclusion: students
recover about a third of the teacher and lose to the free tree; the teacher does not transfer.
Open: nothing from Part A was measured on real generation. Two rules were adopted: fixed-context
coverage is not a speedup, and the baseline is the strong free tree, not the chain.

---

## Part B. November, replay studies of the second draft (both drafters, Nexus A5000, thinking on)

### B1 = Experiment 1. Why does a second draft help? The swap against the second run

Setup: public drafter (and Draft-OPD, and the public drafter with the October add-on weights
"off-a"); target in thinking mode; RTX A5000; the 100 validation answers of `long1`, replayed
(the rounds are plain decoding's own rounds; replay is exact for accepted tokens). Public drafter
181,141 rounds; Draft-OPD 120,835; off-a 71,361 rounds from 50 answers.
Inputs: every second draft here starts from the TRUE break, which is an oracle (in decoding the
break is not known); the token placed at the break is the drafter's own second choice, which is
available; the "right token" rows use the target's token, an oracle; the "target's real hidden
states" row is an oracle. Nothing else is supplied.
Metric: "got past" is the share of breaks at which the target accepts the token at the break;
"tokens added" is the mean extra accepted tokens per round with a break; the first draft is always
retained; all rounds with a break (99.3% of rounds on the public drafter, 97.0% on Draft-OPD).
Timing: none in this entry (see B4 and B5).
Evidence: `docs/notes/WHY_A_SECOND_DRAFT_HELPS.md`, Results 1 to 5; jobs named there. Public drafter:
the swap (second choice at the break, old rest, no second run) gets past 36.1% of breaks and adds
0.646 tokens; the second run given the same token and rewriting the rest gets past 36.1% and adds
0.673 (+0.03 per break, range 0.017 to 0.036); the same drafter re-run freely on its own draft
gets past 12.5% and adds 0.245; the October add-on made to differ gets past 45.4%. Draft-OPD: the
swap 43.8% / 0.828, the rewritten rest 0.912 (+0.085), the right token is the second choice at
45.4% of breaks. Conclusion supported: a second draft helps by handing the target one more
candidate at the break; the second run itself adds about a tenth of that. Open: the share of the
second run's small gain that a trained pass could enlarge (B9 and B10 take this up).

### B2 = Experiment 2. What is a good ending worth? The target's hidden states

Setup: as B1.
Inputs: the right token at the break is an oracle in every row; the "old tokens" row uses what the
first draft already wrote; the "rest rewritten" row is a second run with the right token; the
"real hidden states" row is an oracle (the target's states for the tokens before the break, which
in decoding exist only after the next check).
Metric: extra accepted tokens after the right token, per round with a break.
Timing: none.
Evidence: `docs/notes/WHY_A_SECOND_DRAFT_HELPS.md`, Result 4 (public drafter): old tokens 0.55, rest
rewritten by a second run 0.64, the drafter of the next round with the target's real hidden
states 2.03. Result 5 (Draft-OPD): with the right token, old rest 1.638, rest rewritten 1.826,
then the real hidden states 3.996; real states minus rewritten rest = 2.17 [1.94, 2.37]. For late
breaks (after 5 to 14 accepted tokens) rewriting the rest is worse than keeping the old rest
(−0.26 with the right token in place). Conclusion supported: inside the block the drafter has
tokens and not the target's states, and the states are what a good ending needs; showing it the
right token is not the same as giving it the state for that token. Open: whether a trained second
pass still needs the states (B10).

### B3. The restart at the break: does it need the states, and which (E1 of the restart study)

Setup: public drafter and Draft-OPD; thinking on; A5000; the 100 validation answers; 179,747
rounds with a break (public), 117,090 (Draft-OPD). Jobs `restart-pub-0`, `restart-opd-0`,
`nexus/restart_probe.py`.
Inputs: the drafter is restarted from the RIGHT token at the TRUE break (both oracles). What
varies is what it gets for the target's missing states of the tokens before the restart: the real
ones (oracle), nothing, the last real state repeated, older real states, only the nearest real
state, all but the nearest, or the real ones with noise.
Metric: tokens the target accepts after the right token when the drafter restarts there, per
round with a break.
Timing: none.
Evidence: `docs/notes/SECOND_RUN_RESTART.md`, E1 table. Public / Draft-OPD: real states 2.17 / 3.65;
nothing 0.59 / 0.93; last state repeated 0.44 / 0.62; only the nearest real state 1.91 / 3.18;
all but the nearest 1.28 / 2.38; noise at 25% of each dimension's spread 2.14 / 3.62, at 100%
1.82 / 3.18, at 200% 1.11 / 2.10; for comparison the first draft's old tokens 0.55 / 0.64 and a
second pass inside the block 0.64 / 0.83. Conclusion supported: without the states a restart is no
better than the old tokens; one state, the nearest, carries most of it; a predictor must be within
about one spread of the real state to keep the gain. Open: see B6 (the predictor).

**Reconciling 2.17 and 3.65, and 2.17 again.** Three different quantities share these digits.
(a) B3's 2.17 is tokens accepted after the right token on the PUBLIC drafter when the drafter is
restarted at the break with the real states; B3's 3.65 is the same quantity on DRAFT-OPD. The two
differ because Draft-OPD is the better drafter (its plain chain gives 4.80 tokens a round against
3.20). (b) B2's 2.17 is a DIFFERENCE on Draft-OPD: real states (3.996) minus rewritten rest
(1.826), a measure of how much the states add over a token-only second run. (c) B2's 2.03 is the
public drafter's next-round value after the right token, which should match (a)'s 2.17 in
meaning; they come from two different mechanisms (B2 replays the next round's whole block, B3
restarts the drafter in place with the real states handed in) and agree within 0.14 on the public
drafter. On Draft-OPD the same pair is 3.996 − 1 = 3.00 (B2) against 3.65 (B3), a gap of 0.65 that
is NOT reconciled. The likely cause is that B2's rewritten rows are capped at the block's end while
B3's restart writes a full new block from the right token, but this has not been checked. Treat
B3's numbers as the restart's and B2's as the next round's; do not quote them as the same number.

### B4 = whole-answer replays of the second run against the swap (public drafter)

Setup: public drafter; thinking on; A5000; 50 validation answers replayed from start to end with
each method, the same 50 for every row; plain decoding 3.31 tokens per round.
Inputs: no oracle. Second drafts are placed at the four most likely breaks, scored from the
drafter's own confidence (the D2SD placement); the token at a break is the drafter's second
choice; "same drafter again" re-drafts freely with its first draft shown.
Metric: more accepted tokens per round over the first draft alone, all rounds, original
retained.
Timing: extra drafter time per round measured in replay (the second run's pass), not full rounds.
Evidence: `docs/notes/WHY_A_SECOND_DRAFT_HELPS.md`, Result 6, second table. Same drafter again, one
redraft +5.3% (8.2 ms); same drafter again at four likely breaks +8.4% (12.8 ms); the swap at four
likely breaks, no second run, +18.8% (0.8 ms); second choice at four likely breaks, rest
rewritten by a second run, +20.2% (13.2 ms); the October add-on at four breaks +18.1% (13.0 ms),
made to differ +25.7% (13.4 ms). On the repaired drafter (off-a) the swap on top gives +52.3%.

**Reconciling +8.4% and +20.2%.** Both are whole-answer replays on the same 50 answers with
second drafts at the same four likely breaks. +8.4% is the second run LEFT FREE: shown its own
first draft, it usually repeats its first choice at the break, so it rarely gets past it. +20.2%
is the second run GIVEN the second-choice token at the break and rewriting the rest. The swap,
which gives the token and runs nothing, is +18.8%. So of the 20.2 points, 18.8 come from the token
and 1.4 from the run; the run costs 13.2 ms against the swap's 0.8 ms. This is the whole-answer
form of B1's per-break finding. Conclusion supported: the swap is the cheap, untrained method; a
second run on top of it is not worth its pass unless it gets much cheaper (B7, B8).

### B5 = the swap in real decoding, and what the larger check costs

Setup: public drafter and Draft-OPD; thinking on; A5000; real decoding of long validation
answers with every setting writing the same text (5 public, 7 Draft-OPD answers at the time of
the record); `nexus/time_check.py` for the check's cost.
Inputs: no oracle.
Metric: real tokens per second over plain decoding, all rounds.
Timing: full rounds; the check by amount of text: first draft alone 48.5 ms at 1,000 to 4,000
tokens of text, 54.8 at 8,000, 73.9 at 12,000, 97.3 at 16,000, 135.9 at 24,000; with four
alternatives of 4 tokens +0 to +3.5 ms; the mask costs 0.4 ms.
Evidence: `docs/notes/WHY_A_SECOND_DRAFT_HELPS.md`, Result 8; `docs/notes/DIRECTION.md`, item 4. The swap
gives +13% real tokens per second on the public drafter and +10% on Draft-OPD. Side finding: in
16-bit arithmetic the tree-style check rounds differently from plain decoding and on about 0.6% of
tokens a near tie flips, so no tree check matches plain decoding bit for bit. Conclusion
supported: the swap is a real speedup with no training. Open: small answer counts.

### B6. A predictor of the missing states (E3 of the restart study)

Setup: Draft-OPD and public; thinking on; A5000; trained on training answers at real breaks;
measured on validation answers (12, 3,335 rounds for the restart rows).
Inputs: the predictor reads only what exists at the time of the second run (the drafter's own
final states at the token and the one after it, the token, the last real vector before the
round); its targets at training time are the real vectors (oracle in training only).
Metric: tokens right of the three checked after the restart's first token; share of the gap
between "nothing" and "real states" closed.
Timing: none.
Evidence: `docs/notes/SECOND_RUN_RESTART.md`, "the second predictor's result" and "the states, final
numbers" (`probe-more-opd-0`, `probe-more-pub-0`, 30 answers each); `docs/notes/DIRECTION.md`, November
18 night. Tokens accepted after the restart's first token, Draft-OPD (public drafter in brackets):
nothing 0.97 (0.60), the predictor's states 2.01 (1.32), the target's real states 3.69 (2.11); the
predictor closes about a third of the gap (an earlier probe on 12 answers: 2.07 against 1.11 and
4.51, 28%). Of the three tokens checked after the restart's first token, the frozen whole drafter
gets 1.37 right with predicted states, 2.09 with real, 0.75 with none.
Conclusion supported: a predictor recovers a third to a half; the states cannot be predicted well
enough from what the drafter has. This is the "hidden states" lever and it did not pay.

### B7 = Experiment 3. The second run in real decoding, and DDTree as the new baseline (Draft-OPD)

Checkpoint change: Experiments 1 and 2 were run on the public drafter first (with Draft-OPD
replications); from this experiment on, every tree and second-drafter number is on Draft-OPD only.
The public drafter's rows stop here.

Setup: Draft-OPD; thinking on; A5000; 16 long validation answers, the same text in every row
(`probe-shift-opd-0`).
Inputs: no oracle; restarts at the four likely breaks from the next choice and one token earlier,
with predicted states (B6's predictor), three tokens checked after each; DDTree with 63 nodes from
the first run's scores.
Metric: tokens per round and real tokens per second, all rounds, original retained.
Timing: draft, second run, check and the whole round, measured.
Evidence: `docs/notes/DIRECTION.md`, November 18 afternoon. Plain 4.82 tokens a round (draft 10.2 ms,
check 57.5) at 70.1 tokens per second; the second run 6.24 (+30%) with 14.7 ms of second run, 73.2
tokens per second (+4%); DDTree 6.59 (+37%) for 1.6 ms, 88.1 tokens per second (+26%); DDTree with
the second run on top 7.14 (+48%) for 17.3 ms, 78.2 tokens per second (+12%), slower than DDTree
alone. ReAnchor gave its published +15% tokens but −1% speed (its blocks lengthen the first pass
by 5.7 ms). Conclusion supported: a whole second pass does not pay on this target in this stack;
DDTree is the baseline from here on. Derived, not measured: at 4 ms the second run would be 2%
faster than DDTree with today's tokens.

### B8. Learning during the answer and the long-text window (both drafters)

Setup: public drafter mainly, Draft-OPD for the decisive rows; thinking on; A5000; validation
answers up to 16,384 tokens; real decoding for Result 5.
Inputs: the drafter's extra weights update from the target's own choices during the answer; no
oracle (the signal is what the target already wrote).
Metric: real tokens per second; replay tokens per round for the cheaper variants.
Timing: full rounds in Result 5; the cost of a learning step by text length in Result 4.
Evidence: `docs/notes/LEARNING_DURING_THE_ANSWER.md`, Results 1 to 9 and "Where this leaves the main
line". Showing the public drafter only the last 3,072 tokens: +25% real tokens per second (+61%
beyond 8,000 tokens); add-on weights taught ahead of time: +42%; with the swap on top +42% and
+59%. Learning during the answer loses in real time to weights taught once from as few as ten
answers, on both drafters, and on Draft-OPD it loses to doing nothing; what it learned was a
repair of attention for the current length. Conclusion supported: closed, except for lengths
beyond anything taught ahead of time. Open: the 32,768-token replays named under "Still to come"
were not completed before the line was dropped.

---

## Part C. November 18 to 27, the second run made cheap and then replaced (Draft-OPD only)

### C1 = Experiment 4. The one-layer second drafter, restarting at the break

Setup: Draft-OPD; thinking on; A5000; trained on 366 training answers (one pass; a second pass
over the same answers overfits), measured on 12 validation answers (3,335 rounds); the every-node
tree on 8 validation answers (7,915 rounds).
Inputs: one trained layer of the drafter restarts at the alternative token; it reads the tokens
(and in one variant the states written into the block); no oracle at use time; "real states"
columns are oracles for comparison.
Metric: of the three tokens checked after the restart's first token, how many are right; tokens
per round in replay for the tree.
Timing: a pass costs by its layers, about 1.7 ms each, and hardly by the restarts it holds
(measured); the one-layer pass 6.9 ms in later real-speed runs.
Evidence: `docs/notes/DIRECTION.md`, November 18 night; `docs/notes/SECOND_DRAFTER_RESEARCH.md`. One layer
reading the tokens: 0.87 right of 3 with predicted states, 0.90 with real, 0.86 with none (the
frozen whole drafter: 1.37 / 2.09 / 0.75). The layer learned evenly through its pass (0.65 to 0.95
by fifths) and was still rising when the answers ran out; a second pass over the same answers
reached 1.23 on them and 0.92 on validation, so it learned those answers. Conclusion supported: a
trained layer gets most of a whole drafter's restart quality without the states, and is limited by
how little text it saw, not by its size; the "second run" of Experiments 1 to 3 can be a layer.

### C2 = Experiment 5. The count table (DForkTree's scores, written from the paper)

Setup: Draft-OPD; thinking on; A5000; counts from the training answers of `long1` and all of
`think1`; measured on 8 validation answers (replay) and 3 (real speed).
Inputs: the first run's candidates and a lookup of which token the target wrote after which two
tokens in the training text; nothing trained; no oracle.
Metric: tokens per round in replay (own rounds); real speed over plain, all rounds.
Timing: the table lookup 2.3 to 3.1 ms a round; full rounds in the speed runs.
Evidence: `docs/notes/SECOND_DRAFTER_RESEARCH.md`, November 19 sections; `docs/notes/DIRECTION.md`, "The
second run on top of DForkTree's counts". Right after a fork 39.5% (first run 20.7%). Replay 8.31
tokens a round against DDTree's 7.56. Real speed +28 to +30% over plain against DDTree's +21%.
The one-layer second drafter on top of the counts: +3.4% tokens for 8 ms, not faster than the
counts alone. Conclusion supported: the count table is the strongest free method and the bar any
learned correction must beat.

### C3 = Experiment 6. The pair scores, a corrector that needs no pass

Setup: Draft-OPD; thinking on; A5000; trained on training answers of `long1` plus `think1`
(0.6 hours for `opd-p1`, about 1,500 answers; 2 hours, 2 passes for `opd-p2` and `opd-p2s`);
12 validation answers for fork accuracy, 8 (replay) and 3 (speed).
Inputs: for each node, the drafter's state at the place, the input embeddings of the two tokens
before (from the branch), the candidate's output-head row, and the first run's log-probabilities of
the candidates; `opd-p2s` additionally the three numbers about the token before the place (the
first run's log-probability of it, whether it was the first choice, the first choice's
log-probability), all computed in the first pass; no oracle.
Metric: accuracy right after a fork; tokens per round in replay; real speed, all rounds.
Timing: the scores' tables and search 4.5 ms a round (eager, numpy search); full rounds.
Evidence: `docs/notes/SECOND_DRAFTER_RESEARCH.md`, "Pair scores: result" and "the first clear win";
`nexus/results/next2-replay`, `next3-speed`, `diag5-rows`. Fork accuracy: `opd-p1` 40.2%,
`opd-p2` 42.4%, `opd-p2s` 47.5%. Replay (7 answers): `opd-p2` 8.19, `opd-p2s` 8.67. Real speed (3
answers, same text): plain 5.80 tokens a round at 64.0 ms; DDTree 7.56 at 68.7 ms, +21.2%;
`opd-p1` 8.26 at 72.5 ms, +25.6%; `opd-p2s` 8.75 at 73.2 ms, +31.8%. Conclusion supported: told
how sure the first run was, the pair scores are the first method of ours clearly past DDTree in
real speed, past the count table, with no pass and no stored text. Open: 3 answers; eager timing;
whether the three numbers do more than a yes/no flag (proposed P1).

### C4 = Experiment 7. The diagnosis: why the answer's path leaves each tree

Setup: Draft-OPD; thinking on; A5000; 7 validation answers, 6,993 rounds of DDTree; every tree
built on the same rounds (`nexus/trace_trees.py`, job `next1-trace`).
Inputs: the saved answer gives the oracle of which path is right, used only to classify why each
tree's path stopped; the trees themselves use nothing extra.
Metric: share of rounds stopped by each cause (block end; right token not among the 32
candidates; ranked first but the node budget went elsewhere; ranked 2nd to 4th; ranked 5th or
lower); tokens per round; rounds further or less far than DDTree; "following the answer" tokens
when only the best b children are kept at every node.
Timing: none.
Evidence: `nexus/results/next1-trace/trace.json`; `docs/notes/SECOND_DRAFTER_RESEARCH.md`, "The
diagnosis" and the November 27 reading. DDTree: block end 7.2%, not a candidate 1.1%, ranked first
not kept 8.6%, ranked 2 to 4 42.7%, ranked 5 or lower 40.4%. `opd-p2` against `opd-p2s`: 9.9% →
11.9%, 9.9% → 12.1%, 13.5% → 12.5%, 38.4% → 38.6%, 28.3% → 24.9%. Against DDTree on the same
rounds: `opd-p2` further in 41.9% of rounds, less far in 10.3% (gaining 0.87, losing 0.18 tokens a
round); `opd-p2s` further in 49.4%, less far in 4.5% (gaining 1.16, losing 0.06). Keeping only the
first choice at every node: DDTree 6.00, `opd-p2` 6.03, `opd-p2s` 6.39. The four-layer second
drafter (C5) cuts the two ranking causes to 10.8% and 10.2%. Conclusion supported: the three
numbers act about 70% through better ranking and 30% through less damage to DDTree's good
rounds, consistent with one mechanism (the strength of the correction); the budget cause (12.5%,
0.28 tokens a round if fixed) is untouched by every corrector here. Open: whether a yes/no flag
gives the same (P1).

### C5 = Experiment 8. Deeper second drafters, and every-node correction

Setup: Draft-OPD; thinking on; A5000; two and four of the drafter's layers trained as C1
(`opd-e2`, `opd-e4`); 12 / 7 / 3 validation answers as in C3.
Inputs: the second pass reads the branch's tokens and the first run's states; no oracle.
Metric: fork accuracy; tokens per round (one pass of rows for the first tree's nodes, and "every
node" with more passes until every node has a row); real speed.
Timing: the two-layer pass about 16 ms, four-layer about 27 ms, eager.
Evidence: `nexus/results/next1-trace`, `next2-replay`, `next3-speed`. Fork accuracy: one layer
49.1%, two 55.6%, four 57.3%. Replay (7 answers): one layer 8.21, two 8.35 (8.71 every node), four
8.48 (8.94 every node). Real speed: one layer 8.29 tokens a round at 75.3 ms, +21.3%; two 8.51 at
84.7 ms, +10.7%; four 8.63 at 95.7 ms, −0.6%. Conclusion supported: deeper second drafters rank far
better and lose on time; the cheaper corrector wins in speed. Their every-node numbers are the
practical ceiling for correctors of this family (8.94 against 8.67).

### C8. The ablation of the three numbers: the flag alone does it (November 27, 07:00 UTC)

Setup: Draft-OPD; thinking on; A5000; each variant trained exactly as `opd-p2s` (2 passes, 2
hours, about 5,260 answers of `long1` train plus `think1`); fork accuracy on 12 validation answers;
replay on the same 8 validation answers (6,870 to 6,900 rounds). Jobs `abl1-top1`, `abl2-logp`,
`abl3-scalar`, `abl4-seed`.
Inputs: as C3, with the three numbers cut down: only "was the token before the first choice"
(`opd-p2s-t`); that and the token's log-probability (`opd-p2s-tl`); all three but one scale per
token instead of per rank (`opd-p2s-g`); all three again with seed 1 (`opd-p2s-s1`). No oracle.
Metric: accuracy right after a fork (true prefix); tokens per round in replay, own rounds.
Timing: none (the cost is the same for all).
Evidence: `nexus/results/abl1-top1` to `abl4-seed`, `status.json` and `replay/status.json`.
Right after a fork: `opd-p2s` 47.5%, flag only 47.2%, flag and log-probability 47.3%, one scale
per token 47.9%, seed 1 47.0%; without any of them (`opd-p2`) 42.4%. Tokens a round: flag only
8.674, flag and log-probability 8.681, one scale per token 8.713, seed 1 8.695, against `opd-p2s`
8.667 (7 answers) and `opd-p2` 8.19 (7 answers). The spread across all four is 0.04 tokens a
round and the seed-to-seed difference 0.03. Conclusion supported, by the rule fixed in advance
(flag alone at 8.5 or more): the gain of the three numbers is entirely the yes/no flag "was the
token before the first run's own first choice", and a single learned scale per token carries it
as well as a scale per rank. The continuous confidence adds nothing measurable. What stands is
narrower than the November 27 reading claimed: a learned per-node corrector needs DForkTree's
on-path/off-path distinction as an input, and with it gains +0.48 tokens a round (+5.9%) over the
same corrector without it; DForkTree's fixed weights are the same idea in a count table. This is
not new in kind. Open: whether the flag's gain is the same for other correctors (TreeFlash's head,
GRAFT's), which would make it a general finding about learned correctors rather than ours.

### C9. Can the drafter's alternatives be read out early? (November 27, 07:05 UTC, untrained)

Setup: Draft-OPD (5 layers); thinking on; A5000; 24 validation answers of `long1`, an anchor every
16 tokens (10,220 first runs); the states after every layer read with the drafter's final norm and
the output head, untrained (`nexus/early_readout.py`, job `probe1-readout`, 1 minute).
Inputs: the readouts use only the first run's own states; the answer is used only to score them.
The four breaks are chosen by each readout's own confidences with the break-score rule (and, for
comparison, by the last layer's confidences with the early readout's tokens).
Metric: the right token in the readout's top 1 / 2 / 8 over the block's places 1 to 15; the
first choices right in a row from the block's start; of the four branches (first choices before
the break, second choice at it), the share whose whole prefix matches the answer.
Timing: the readout (norm and head over a block of 16) 1.18 ms, measured.
Evidence: `nexus/results/probe1-readout/status.json`. Top 1 / top 2 / right in a row: after layer
1: 3.7% / 5.6% / 0.22; layer 2: 10.1% / 14.9% / 0.66; layer 3: 21.6% / 30.1% / 1.51; layer 4: 33.0%
/ 42.1% / 2.73; last layer: 44.7% / 53.5% / 5.28. Branches with the whole prefix right, own
breaks: layer 2 4.7%, layer 3 7.0%, layer 4 7.3%, last layer 9.8%; with the last layer's breaks and
the early tokens: 2.2%, 4.0%, 6.1%. Conclusion supported: untrained, the early readouts are poor
(at layer 3 the chain of first choices is right for 1.5 tokens against 5.3 at the end), so the
untrained version of branching inside the drafter has no useful inputs; the whole-prefix share
falls less (7.0% against 9.8%) only because the poorer confidences place the breaks earlier
(mean place 2.6 against 4.3), where short prefixes are easier. Note also the ceiling this metric
puts on the four-branch structure itself: even the final readout gives 9.8% of branches a right
whole prefix, about 0.4 useful branches a round. Open: whether a trained intermediate readout
(LayerSkip-style) closes the gap, which is the next test if the cost probe (P10) is affordable.

### C10. Real speed on the standard benchmark prompts, thinking off (November 27, 07:40 UTC)

Setup: Draft-OPD; target with thinking OFF (the class setting); A5000; 10 prompts each of GSM8K,
MATH-500, HumanEval and MT-Bench (the first turn, `dflash/benchmark.py`'s fixed selection), the
target's own answers, every setting writing the same text; counts from `long1` train and `think1`
(job `conf3-bench`, 17 minutes; 3,095 to 4,355 rounds).
Inputs: no oracle. Note that the drafter and the corrector were trained on thinking-mode text and
are used here on non-thinking answers.
Metric: tokens per round and real tokens per second over plain, all rounds.
Timing: full rounds (eager).
Evidence: `nexus/results/conf3-bench/status.json`. Over all 40 prompts: plain 7.17 tokens a round
at 64.6 ms; DDTree 8.89 at 69.6 ms, +15.1%; count table 9.64 at 72.0 ms, +20.6%; pair scores
with the flag (`opd-p2s`) 10.09 at 73.4 ms, +23.8%. By benchmark (DDTree / count table / pair
scores over plain): GSM8K +25.6 / +29.4 / +33.6%; MATH-500 +3.9 / +12.6 / +15.1%; HumanEval
+32.9 / +28.6 / +32.5%; MT-Bench +35.7 / +38.4 / +43.2%. Conclusion supported: on the standard
prompts with thinking off, the corrector is +7.6% over DDTree and +2.7% over the count table in
real speed (eager), the same picture as on the long thinking answers (+8.7% over DDTree on 3
answers); it loses nothing on code (HumanEval ties DDTree where the count table falls behind).
Its extra cost is 3.8 ms a round. Open: 10 prompts a benchmark; graphed timing (`cost2-search`).

### C11. What branching inside the drafter would cost (November 27, 08:00 UTC)

Setup: Draft-OPD (5 layers); A5000, eager; 3 validation answers, a round at 1,024, 4,096 and
8,192 tokens of text; medians of 15 timed calls after warming up; the drafter reading a 2,048-token
window (a 512 window gives the same within 0.2 ms) (`nexus/branch_cost.py`, job `probe2-cost`).
Inputs: timing only; the branch tokens come from the untrained readout, which does not affect the
cost.
Metric: milliseconds per round of each setting; the target's check by rows; the relative token
gain each setting needs to break even against DDTree's round (first run + 1.6 ms + the 64-row
check).
Evidence: `nexus/results/probe2-cost/status.json`. First run 8.4 to 8.6 ms; first run plus the
readout and the choice of breaks after layer 2 or 3: 10.0 ms (the readout about 1.5 ms, the head
over 16 places 1.2 of it); the method, k layers on the block then the rest on five blocks: 11.4 ms
at either split (+2.9 to +3.0 ms; three layers on 80 positions instead of 16 add about 1.4 ms, so
positions are cheap but not free in eager mode); first run plus a whole second pass on the
branches: 16.6 to 16.8 ms (+8.2 ms). The check: 64 rows 48.1 ms at 1k and 4k, 65.1 at 8k; 76 rows
+0 to +1.5 ms at 1k and 4k but +6.5 ms at 8k; 128 rows about 1 ms more than 76. Break-even gain
for the method: 4.8% (1k), 7.7% (4k), 12.8% (8k) with the branches' rows added; about 5% at every
length if the branches stay within 64 rows. Conclusion supported: the method's own cost is
affordable (about 3 ms, a 5% gain needed); there is a cliff in the check right above 64 rows at
long context, on which DDTree's 63 nodes plus the root sit, so branches must be fitted inside the
64 rows rather than added. Open: the oracle room (`oracle1-branches`, running) and, if there is
room, the early-readout training test.

### C12. Ordering against strength: what the teacher knows (November 27, 08:15 UTC)

Setup: Draft-OPD; thinking on; A5000; 8 validation answers, 7,900 rounds of DDTree, every arm built
on the same rounds with the same builder and budget and a teacher row for every node (`SecondTree.mix`,
job `swap1-order`, trace half). Two harness checks: the pair scores rebuilt in the harness reproduce
their own tree exactly (0 rounds further or less far); the teacher without chains reproduces the
every-node teacher (differs on 0.4% of rounds).
Inputs: at every node, the four-layer second drafter's log-probabilities of the 32 candidates and the
pair scores' (with the flag, `opd-p2s`) of the same candidates, each normalized with its own
"another token" mass; the arms swap the ORDER of the candidates and the sorted VALUES between the two.
Metric: tokens per round; rounds further and less far than the pair scores and tokens gained and
lost there; stop causes.
Timing: none (an offline diagnostic; the teacher costs 27 ms a pass).
Evidence: `nexus/results/swap1-order/trace/trace.json`. Pair scores alone 8.665; teacher alone
8.976; teacher's order with the pair scores' values 8.691 (against the pair scores: further in
21.9% of rounds gaining 0.41, less far in 17.2% losing 0.38, net +0.03); pair scores' order with the
teacher's values 8.522. Keeping the best 2 children everywhere, the teacher's order gives 9.10 in
both arms that use it, against 8.63 for the pair scores' order. With the teacher's order and the
cheap values, "ranked first but the budget went elsewhere" rises from 12.7% to 19.1% of rounds.
Conclusion supported: the teacher's value is not its ordering alone (which transfers almost nothing)
nor its strengths alone (which harm); it is the two together, the probabilities it gives its ordered
candidates. The calibration explanation of C4's reading is wrong as a mechanism. For distilling the
teacher into a cheap corrector this rules out a ranking (pairwise) loss and leaves ordinary
probability-matching KL over the candidates; whether that beats the target's labels at equal data is
the one open comparison (P7, narrowed).

### C13. The room for branching at the likely breaks, an oracle (November 27, 08:50 UTC)

Setup: Draft-OPD; thinking on; A5000; 8 validation answers, 7,900 rounds of DDTree, every tree on
the same rounds (`dflash/redraft.py: OracleBranches`, job `oracle3-branches`, trace half; the
replay half failed on a harness detail and was not needed).
Inputs: DDTree's tree plus four branches at the drafter's likely breaks (the break-score rule on the
final layer's confidences); each branch is the first choices before the break, the second choice at
it, then the ANSWER's own next tokens (an oracle: a perfect continuation whenever the alternative is
right), 3 tokens (`t3`) or to the block's end (`t15`); either added to the 63 nodes or inside a
63-node budget with a smaller first tree (`f47`, `f31`).
Metric: tokens per round; rounds further and less far than DDTree and than the pair scores.
Timing: none.
Evidence: `nexus/results/oracle3-branches/trace/trace.json`. DDTree 7.565; oracle branches, 3
tokens, added 8.369 (+10.6%; further than DDTree in 35.1% of rounds, never less far); inside the
budget 8.269 (+9.3%); to the block's end 11.546 (added) and 11.355 (inside the budget); the pair
scores with the flag 8.665 (+14.5%). Against the pair scores, the 3-token oracle is further in 25.8%
of rounds (gaining 0.49) and less far in 34.7% (losing 0.78). Conclusion, stated precisely: with the tested four branch locations, three-token continuations
and the 64-row budget, perfect continuations raise acceptance from 7.57 to 8.27 tokens a round.
That leaves 9.3% headroom over DDTree and remains below the existing corrector's 8.67 on the same
rounds. This configuration is not pursued, and nothing was trained. Two qualifications keep the
conclusion honest. First, the bound is for these selected branches and this construction; training
that changed the branch selection would change the bound. Second, lower acceptance alone does not
prove lower speed; a sufficiently cheaper method could still win, and C11 gives the cost of this
construction (about 3 ms, a 5% gain needed) but no trained version was timed, so stopping is a
research-priority decision on limited headroom, not a demonstrated speed impossibility. Neither
qualification obliges further work on it. What the oracle also shows: the room is in the length of a
right continuation (to the block's end, 4 tokens a round), which a drafter cannot write inside the
block without the target's states (B2, B3). This result does not by itself send the project back
to a corrector; it eliminates one concrete way of avoiding the second pass.

The sweep (`oracle4-sweep`, same rounds): inside the 64-row budget, 4 breaks × 3 tokens 8.27
(+9.3%), 8 × 3 8.36 (+10.4%), 4 × 6 9.32 (+23.2%), 8 × 6 9.38 (+24.0%); with rows added +10.6%,
+13.1%, +25.5%, +29.8%. The room is in the continuation length, not the number of breaks. Read
against B2 (a drafter's continuation after the right token is worth 0.64 tokens where the answer's
own tokens are worth 2.03, about a third), a third of the 6-token oracle's room is about +0.5
tokens over DDTree, near 8.1, below the corrector's 8.67. The decision stands; what would change it
is a continuation far better than a drafter writes inside the block, which is the hidden-states
question (B2, B3, and the D2SD probe of P4).

### C14. The confirmation on 30 answers (November 27, 11:40 UTC)

Setup: Draft-OPD; thinking on; A5000, eager; 30 long validation answers (over 2,000 tokens each),
the same text in every row, 29,060 to 44,187 rounds per setting (job `conf1-speed`, 3.3 hours).
Inputs: no oracle. Metric: tokens per round and real tokens per second over plain, all rounds.
Timing: full rounds. Evidence: `nexus/results/conf1-speed/status.json`. Plain 5.22 tokens a round
at 65.9 ms; DDTree 7.03 at 71.0 ms, +25.0%; count table 7.58 at 73.3 ms, +30.7%; pair scores
without the flag (`opd-p2`) 7.55 at 74.5 ms, +28.1%; with the flag (`opd-p2s`) 7.93 at 75.4 ms,
+32.9%. Conclusion supported: the corrector's confirmed margin in eager timing is +6.3% over DDTree
and +1.7% over the count table; the flag is worth +4.7% in real speed (+0.38 tokens a round). The
3-answer numbers of C3 (+8.7% over DDTree) were an overestimate. Open: the graphed timing (C7's
`cost2-search`, 4 answers: the corrector's cost 1.7 ms instead of 4.4, about +12% over DDTree and
+3.5% over a graphed count table) on these 30 answers.

### C15. Teacher and student: the target's labels are as good as the teacher (November 27, 15:30 UTC)

Setup: Draft-OPD; thinking on; A5000; the pair scores with the three numbers trained as `opd-p2s`
(two passes) with a KL to the four-layer second drafter's probabilities of the same 32 candidates
(and "another token") at 4 places of each round, mixed with the target's labels at weights 0.25,
0.5 and 1 (`train_pairs --teacher opd-e4`; jobs `dist1-a25`, `dist2-a50`, `dist3-a100`, 3.4 hours
each, 6,150 to 6,170 answers; the weight-0 controls `opd-p2s` and `opd-p2s-s1` had 2 hours and
5,230 to 5,260 answers, so the teacher runs saw about 17% more text). Fork accuracy on 12 validation
answers; replay on the same 8.
Inputs: the teacher scores the candidates given the answer's true tokens before the place (its
rows cost by their number, hence 4 places a round); no oracle at use time.
Metric: accuracy right after a fork; tokens per round in replay.
Timing: none (the student's cost is unchanged).
Evidence: `nexus/results/dist1-a25`, `dist2-a50`, `dist3-a100` (`status.json`, `replay/status.json`).
Weight 0.25: 47.7% after a fork, 8.696 tokens a round; 0.5: 47.1%, 8.673; 1 (the teacher alone):
45.1%, 8.512; the controls: 47.5% / 8.667 and 47.0% / 8.695. Conclusion supported: matching the
teacher's probabilities adds nothing within seed noise (0.03) even with more text, and the teacher
alone is worse by 0.18 tokens a round and 2.4 points at the fork. For this cheap corrector the
target's own labels are as good as or better than the four-layer teacher. With C12 (a ranking loss
transfers nothing) this closes the distillation route. This is the controlled comparison the
November 26 reading found unpublished, and its answer is negative.

### C16. The D2SD second drafter made here: the states still limit a trained pass, and it loses on time (November 27, 17:10 UTC)

Setup: Draft-OPD as the first drafter; thinking on; A5000; the D2SD second drafter trained in
`loop4-d2sd` and `loop6-d2sd` (a separate whole drafter started from Draft-OPD, D2SD's views,
β = 0.85, 3.7 hours after the resume, 7,690 answers). Probe on 30 validation answers (39,635 rounds
with a break, `d2sd1-probe/probe`); replay on 8 (`d2sd1-probe/replay`); real speed on 7 long
answers, the same text in every row (`speed2-d2sd`, eager except the two graphed trees).
Inputs: the probe restarts at the TRUE break from the RIGHT token (oracles) and varies what the
second drafter gets for the target's missing states; the replay and the speed run use the four
likely breaks and the drafter's second choice (no oracle).
Metric: tokens accepted after the right token (probe); tokens per round; real speed over plain.
Timing: full rounds in the speed run.
Evidence: probe, tokens after the right token: the first draft's old tokens 0.66; the trained
second drafter rewriting the rest with tokens only 1.59 (the original drafter in B3: 0.83); the
trained drafter restarted with nothing 0.94, with the predictor's states 1.83, with the target's
real states 3.27 (the original: 0.93, 2.01, 3.65). Replay, 8 answers: plain 5.72; the same drafter
again at four breaks 6.37 (+11.3%); the trained second drafter at four breaks 6.99 (+22.3%). Real
speed, 7 answers: plain 5.88 tokens a round at 65.0 ms; drafter again at four breaks 7.00 at 81.0
ms, −4.4%; the trained second drafter at four breaks 7.19 at 79.0 ms, +0.7%; DDTree 7.72 at 70.3
ms, +21.3%; the count table as a graph 8.51 at 71.2 ms, +32.3%; the pair network with the flag as
a graph 8.89 at 72.1 ms, +36.3% (+12.4% over DDTree, +3.0% over the graphed count table).
Conclusion supported: training the second drafter for the job closes about a third of the gap
between a token-only ending and one with the target's states (0.83 → 1.59 against 3.27), so the
missing states limit a trained pass too, not only an untrained one (Experiment 8's question); and
the trained second pass loses on time here (its 14 ms pass eats its +22% tokens), below DDTree
alone in both tokens and speed. By P4's rule the main line stays with the pass-free corrector
(Lane B). D2SD's own paper reports +20% speed for its second pass on a stack where the pass costs
about 4 ms; on an eager 65 ms round with a 14 ms pass it cannot pay.

### C17. Where the missing tokens sit (November 27, 17:40 UTC)

Setup: as C4 (Draft-OPD, 7,900 rounds of DDTree, 8 validation answers); the trace records, for a
stop at a token not among the first run's 32 candidates, that token's rank in the first run's whole
vocabulary and the distance past the chain of first choices (job `diag6-rank`).
Evidence: `nexus/results/diag6-rank/trace/trace.json`. For the pair network with the flag (929
such stops, 11.8% of rounds): rank 33 to 64 in 52 to 60% of them, 65 to 128 in 20 to 28%, 129 to
1,024 in 16 to 20%, beyond 1,024 in 2 to 3%, the median rank 56 to 63, the same at every distance
past the chain (0 to 4 or more). The same for DDTree's 84 such stops and the four-layer drafter's
1,217. Conclusion supported: staleness does not push the missing tokens far down the vocabulary;
widening the candidates to 64 at every node would recover about half of these stops and 128 about
three quarters, with no stored text; the prize is about +0.07 tokens a round at 64 and +0.09 at 128
(each stop is worth about one token), against a scoring lattice two or four times larger. A trigram
proposer is not needed. Open: the cost of the wider lattice in the graphed search.

### C18. A 127-node corrector tree is slower as the pipeline stands (November 27, 17:40 UTC)

Setup: Draft-OPD; A5000; the pair network with the flag as a CUDA graph with 63 and 127 nodes;
20 benchmark prompts with thinking off (5 each of GSM8K, MATH-500, HumanEval, MT-Bench) and 4 long
validation answers, the same text in every row (job `cost3-tree127`).
Evidence: `nexus/results/cost3-tree127/status.json` and `long/status.json`. Benchmark prompts:
plain 8.27 tokens a round at 67.5 ms; DDTree 9.86 at 74.0, +8.6%; 63 nodes 11.39 at 74.9, +24.1%;
127 nodes 11.72 at 87.7, +9.0%. Long answers: plain 5.71 at 68.5; DDTree 7.50 at 74.9, +20.0%; 63
nodes 8.64 at 76.7, +35.0%; 127 nodes 9.14 at 94.0, +16.5%. Conclusion supported: 127 nodes gains
3 to 6% tokens and loses 13 to 17 ms a round, far more than the check's 1 to 7.5 ms (C11): the
rest is our tree build and the host-side trie and mask for twice the rows. A larger tree pays only
if the build and the mask are made as cheap as the check; a context-gated 127/63 rule is moot until
then. Also on these runs the graphed 63-node corrector is +14.3% over DDTree on the benchmark
prompts and +12.5% on the long answers.

### C19. The staleness gate on the correction adds nothing real (November 27, 20:10 UTC)

Setup: Draft-OPD; thinking on; A5000; the pair network with the flag retrained with a learned
gate on the strength of its correction, fed four numbers about the branch (how many places since
it first left the first draft's path, how many since it last left it, how many forks, and the
first draft's log-probability gap), zero-started so it begins as the flag network (`opd-p2s-b`;
job `stale1-branch`, 2.01 hours, 5,235 answers, the same recipe as `opd-p2s`).
Inputs: the same training text as C3 and C8.
Metric: right-after-fork accuracy on the validation places; replay tokens a round on the 8 replay
answers; the trace on the same 7,900 rounds against `opd-p2s`.
Timing: no new timing; the gate is four numbers through a 4-32-1 network, inside the graphed
scoring.
Evidence: `nexus/results/stale1-branch/status.json`, `replay/`, `trace/`. Validation after a
fork 48.06% (flag network 47.46%). Replay 8.721 tokens a round against 8.667 for the flag network
and 8.695 for its second seed (C8). On the same rounds 8.709 against 8.665: further in 12.7% of
rounds, less far in 9.7%, gaining 0.191 and losing 0.147 tokens a round, net +0.044. Stop causes
unchanged: budget 13.3% against 12.7%, ranked 2 to 4 at 37.7% against 38.9%, 5 and beyond 24.6%
against 24.7%.
Conclusion supported: the gate moves the result by about 0.04 to 0.05 tokens a round, the size
of the seed difference between two flag networks (0.03), and the budget stops it was meant to
reduce did not fall. Knowing how stale the branch is does not tell the corrector anything the
flag did not. The flag network stays the method; the gate is not reported as a gain.

### C20. The graphed count table and corrector on the 40 benchmark prompts (November 27, 20:10 UTC)

Setup: as C10 (40 prompts, thinking off, 10 each of GSM8K, MATH-500, HumanEval, MT-Bench),
with the count table and the flag network recorded as CUDA graphs (`gctree63`,
`gptree63@opd-p2s`; job `zbench-graph`, 19 minutes). DDTree is eager as in C10.
Evidence: `nexus/results/zbench-graph/status.json`. Over all 40: plain 7.17 tokens a round at
65.0 ms; DDTree 8.89 at 69.9, +15.2%; graphed count table 9.65 at 69.9, +25.0%; graphed flag
network 10.10 at 71.0, +28.8%. By source (tokens a round, speed over plain): GSM8K DDTree 7.27
+25.8%, count 7.84 +34.2%, network 8.38 +41.1%; MATH-500 DDTree 11.05 +4.0%, count 12.48 +17.2%,
network 12.83 +19.1%; HumanEval DDTree 6.64 +32.9%, count 6.70 +32.7%, network 7.10 +38.4%;
MT-Bench DDTree 5.27 +35.8%, count 5.53 +41.3%, network 5.95 +49.9%.
Conclusion supported: with its scoring graphed the network is +13.6 points over DDTree on the
standard prompts (C10 eager: +8.7) and +3.8 over the graphed count table, and it is now above
both on HumanEval in speed, not only in tokens (C10's tie was the 4.4 ms eager scoring). The
graphed count table costs the same time as DDTree (69.9 ms both), so the whole of its gain and
most of the network's is tokens, not timing. This replaces the 4-answer graphed numbers of C7 as
the benchmark figure; the 30 long answers are still eager only (C14).

### C21. Real second drafters against DDTree on the same 8 answers, alone and inside the tree (December 1)

Setup: Draft-OPD; thinking on; A5000; real decoding on the same 8 long validation answers as C16, every row
writing the same text. Second drafters that write new tokens: the one-layer drafter of November 18 (`warm-opd-r1`,
reads the tokens; `warm-opd-w1`, given the first token only), restarting at the four likely breaks with no predicted
states (`restart4n~NAME`); the whole frozen drafter restarting the same way (`restart4n`); the retrained D2SD
second drafter (`branches4@drafter-opd-d2sd`). Jobs `cmp1-small` (on the plain draft), `cmp2-tree` (on top of
DDTree's 63 nodes, more nodes in all), `cmp3-matched` (inside DDTree, 63 nodes in all: the second drafter's rows
take the place of DDTree's least likely nodes, `tree63m_...`).
Evidence: `nexus/results/cmp1-small`, `cmp2-tree`, `cmp3-matched` (`status.json`, `answers.json`).
On the plain draft (plain 5.77 tokens a round at 63.9 ms): one layer 6.81 at 72.4 ms, +4.3%; whole drafter 6.88
at 80.0 ms, -4.6%; D2SD 7.01 at 77.5 ms, +0.1%; DDTree 7.59 at 68.9 ms, +22.1%; flag network graphed 8.71 at
70.5 ms, +36.8%.
On top of DDTree: DDTree 7.59, +22.2%; with the one layer 7.75 at 75.9 ms, +14.0%; with the whole drafter 7.94 at
83.1 ms, +6.7%.
Inside DDTree, 63 nodes (verified nodes a round, counting the block's first token, in brackets): DDTree 7.59 (64)
at 69.6 ms, +22.4%; D2SD 7.84 (62.1) at 79.4 ms, +10.8%, its pass 11.0 ms a round; one layer 7.06 (59.3) at
73.0 ms, +8.5%, its pass 5.1 ms; whole drafter 6.55 (64) at 79.6 ms, -7.6%; count table graphed 8.30 (64) at
70.2 ms, +32.7%; flag network graphed 8.71 (64) at 71.3 ms, +37.1%. First draft 8.6 ms and target check 55 to
59 ms a round in every row.
Conclusion supported: no second drafter beats DDTree, alone, on top of it, or inside its budget. Inside the
budget the one-layer drafter's rows are worth fewer tokens than the DDTree nodes they replace (7.06 against
7.59), so no speed-up of its pass can help. D2SD's rows are worth 0.25 tokens a round more than the nodes they
replace (+3.3%); to break even with DDTree its pass would have to cost about 2.3 ms instead of 11.0, below the
8.6 ms of the first draft by the same five-layer drafter, so a CUDA graph cannot close it.

### C6. The published second passes made here (D2SD, D-Loop)

Setup: Draft-OPD; thinking on; A5000; `nexus/train_loop.py` (D-Loop: the same drafter retrained
with prefix and suffix views, β = 0.7, τ = γ = 7, learning rate 2e-4; D2SD: a separate drafter
trained the same way, β = 0.85, rate 1e-4, all weights).
Status: D2SD trained (`loop6-d2sd`, 3.68 hours after the resume, 7,690 answers, loss 2.11; on
12 validation answers its second pass is right at 79.3% of places after a restart given true
prefixes, 80.9% after one revealed token); its probe, replay and speed comparison died on a loading
bug (a saved drafter could not be loaded outside the benchmark script; fixed) and are queued again
(`d2sd1-probe`, `speed2-d2sd`). D-Loop ran out of memory three times (all weights, two passes of the
same drafter backed through, with the target loaded; 24 GB), down to 4 blocks an update and a
1,024-token window, and is not reproduced here. D2SD fits; its run was stopped at 1.3 hours on
November 27 to free a GPU for the probes of C9 and C11 and resumes from its saved weights
(`loop6-d2sd`, `--start-from-drafter`) after them. The first D2SD training (`loop1-d2sd`) ran 0.5 hours (1,048 answers,
loss falling) and died at its first checkpoint save when the home folder filled; the first
D-Loop training (`loop2-dloop`) died out of memory and was requeued with smaller groups. Both are
queued again (`loop3-dloop`, `loop4-d2sd`). Nothing from this entry is evidence yet.

### C7. The search done on the GPU, and as a CUDA graph (engineering, queued)

Setup: as C3; `CountTree(fast=True)` searches in tensors of fixed shape, `graph=True` records the
whole build as one CUDA graph; the tree is the numpy search's (test
`test_tree_with_counts_searched_in_tensors`).
Status: queued as `cost1-search`; no measurement yet. The purpose is the corrector's 4.5 ms,
against GRAFT's 0.3 ms, DForkTree's 0.9 ms tree build, and DSpark's head at 0.2 to 1.3% of a
round.

---

## Part D. What the three literature readings established (November 26 to 27)

Known before us and confirmed by our measurements: the hidden-state cause (DForkTree 2611.12356:
top-1 after a fork 29% → 84% with the target's features, 37 to 39% with tokens); a second pass not
paying for itself (DForkTree's LoRA pass +1 to 2.9% tokens for 2.5 to 6.2 ms); one or two tokens
carrying most of the branch information (2608.27339; DForkTree's bigram and trigram counts, no
4-gram gain); distilling a re-anchored drafter into a head (DForkTree's appendix, never compared
with target-label training); over-strong corrections hurting (GRAFT's β sweep); drafter passes
nearly free in positions (MFD 2611.13017: 3.70 ms at 16 positions, 4.24 at 64).

The published comparator for C3: TreeFlash (2606.03819, EMNLP 2026 Findings), a one-token head
after the backbone, +12.4% tokens and +9.1% speed over DDTree at 64 nodes on Qwen3-4B. Ours is
+14% tokens (7 answers) and +8.7% speed (3 answers) over DDTree: parity, at 4.5 ms where TreeFlash's
head is cheaper. Published margins over DDTree with the same drafter: DForkTree +15.1%, TreeSpark
+9 to +16% tokens, Weaver +6 to +15%, UBTree +25.3% with a retrained drafter.

Ours, as far as the readings found: splitting the second draft's gain into token, run and states
on the same rounds (B1, B2); the per-cause accounting of why a tree's path stops with each
method's gain attributed to causes (C4); continuous first-run confidence about the token before a
place as an input to a learned per-node scorer, with its measured gain and its trace reading (C3,
C4). C8 settled the last: it is not distinct from DForkTree's on-path flag; the flag alone gives
the whole gain.

Withdrawn on November 27: drafting the tree in the drafter's first pass by giving extra positions
the alternative token at a fork. The alternative token is an output of that pass and cannot be its
input; any repair is a second pass, which is C1 and C5.

---

## Part E. Proposed experiments (not evidence; each with what it must show)

P1, now done (November 27, 07:00 UTC; moved to C8 below). The result: the flag alone does the
whole job.

P2. Confirmation of C3's speed (queued, `conf1-speed`: up to 30 long validation answers; DDTree,
count table, `opd-p2`, `opd-p2s`) and on 40 standard-benchmark prompts with thinking off
(`conf2-bench`: GSM8K, MATH-500, HumanEval, MT-Bench; `live_speed.py --bench`). Rule: a margin
over DDTree below +5% ends the speed claim.

P3. The corrector's cost (queued, `cost1-search`): numpy search against the tensor search against
the CUDA graph, same trees, 4 answers. Target under 1.5 ms. Derived: at 0.8 ms and the same
tokens the margin over DDTree would be about +14%.

P4. The retrained drafters (queued, `loop3-dloop`, `loop4-d2sd`), then a probe with nothing,
predicted and real states (B3's question for a trained pass), and replay with DDTree on the same
answers. Rule: if a retrained drafter with plain DDTree is close to or above `opd-p2s`, the main
line after the class moves to the drafter.

P5. The budget cause (C4's 12.5%, 0.28 tokens a round): a few learned temperatures over depth and
on/off the path on top of `opd-p2s`, fit on training answers; one job. Not built. The staleness
gate (C19) aimed at the same stops and did not move them, which lowers the odds for P5.

P6, redirected by C17: widen the candidates to 64 (or 128) in the graphed search instead of
trigram proposals; worth about +0.07 to +0.09 tokens a round if the lattice stays cheap; one job.

P8, closed by C18: a 127-node tree loses 13 to 17 ms a round in our build and mask; only worth
revisiting with a GPU-side mask and trie.

P7. The ranking cause, narrowed by C12: the four-layer drafter as a teacher for the pair scores
with a probability-matching KL over the candidates (not a ranking loss, which C12 rules out), at
mixing weights 0, 0.25, 0.5, 1 against the target's labels alone, equal data (not published
anywhere); and the pair scores told the first run's probability of the whole branch prefix and the
distance from the fork rather than two tokens; two jobs.

P8. A 127-node tree, since the check is flat to the tile (A3); one job.

P10, closed. Branching inside the drafter (proposed November 27): the three checks were run before
any training. C9: untrained early readouts are poor (a useful branch in 28% of rounds at layer 3
against 39% at the end). C11: the cost is affordable (about 3 ms, a 5% gain needed inside 64 rows).
C13: the oracle ceiling of the structure with 3-token continuations inside the budget is +9.3% over
DDTree, below the corrector in hand. Stopped on limited headroom, by the rule fixed in advance; no
training was done; the two qualifications are in C13.

P7, done: see C15 (the teacher adds nothing; the teacher alone is worse). P2, done: see C14.

P4, done: see C16; the retrained second drafter does not reach DDTree, so the main line stays with
the corrector. What was P4: the D2SD training (`loop6-d2sd`, resumed) and, when it ends, its
acceptance and full decoding speed against the matched baselines on the same answers (plain,
DDTree, the count table, the corrector). That is the test of whether learned branch continuations
give enough extra progress to justify their computation.

P9. Plain-mode text: generate answers with reasoning off and rerun the main table, since the class
setting is plain mode and all November numbers are on thinking-mode text.

Bars, fixed now: a workshop result needs graphed real speed of +12 to +15% over DDTree on the
standard suite, +3 to +5% over the count table on the same drafter, the corrector under 1 ms, and
P1 showing where the gain comes from. Below that it is a class report of a measured chain.

---

## Dates, constraints, and where things are

The class report is due December 3. Copy everything off the cluster by December 28; the account is
deleted January 1, 2027. Home folder quota 32 GB (an unused 6.6 GB environment was removed on
November 27 after it filled the folder and silenced the runner for three hours). The runner
restarts with one line on nexusclass01; jobs delete nothing; job code copies live under
`/tmp/specdec-code-$USER/`.

Records: `results/SUMMARY.md` (Part A, written November 3); `docs/notes/WHY_A_SECOND_DRAFT_HELPS.md`
(B1, B2, B4, B5); `docs/notes/SECOND_RUN_RESTART.md` (B3, B6); `docs/notes/LEARNING_DURING_THE_ANSWER.md`
(B8); `docs/notes/DIRECTION.md` (B7, C1, C2, day by day); `docs/notes/SECOND_DRAFTER_RESEARCH.md` (C1 to C5,
Part D); `nexus/results/<job>/` (every job's status, answers, traces); `nexus/queue/<job>.sbatch`
(what each job ran and why). Checkpoints on the cluster in `~/specdec-ckpt`: `warm-opd-e1/e2/e4/
e1m1.pt`, `pairs-opd-p1/p2/p2s.pt`, `restart-opd-m0.pt`, and the drafters being trained.
