"""One real round of decoding, in words, for the demo slide.

Decodes a few GSM8K questions with plain DFlash and with the one-layer second drafter (DLayer,
the setting plain+restart4n~opd-r1 of nexus/live_speed.py). The second drafter's decoding follows
plain decoding's answer, as in live_speed.py, so both write the same text. Every DLayer round is
recorded: the first draft (what plain DFlash would check at that point), the branches the second
drafter wrote at its likely breaks, and how many tokens of each the target accepts (the target's
choices are plain decoding's tokens). The rounds where a branch beat the first draft by the most
are written out in words to demo.txt, with the whole answer's tokens per round for both settings.
"""

import argparse
import json
import os
import time

import torch

from dflash.adapt import attach_adapters
from dflash.benchmark import load_transformers_models, stop_token_ids
from dflash.redraft import dflash_generate_redraft
from nexus.adapt_drafter import build_trainers
from nexus.live_speed import bench_prompts
from nexus.redraft_long import find_drafter, make_method


class Spy:
    """Passes everything to the second drafter and keeps what it was given and what it returned."""

    def __init__(self, inner):
        self.__dict__["inner"] = inner
        self.__dict__["rounds"] = []

    def __getattr__(self, name):
        return getattr(self.__dict__["inner"], name)

    def __setattr__(self, name, value):
        setattr(self.__dict__["inner"], name, value)

    def __call__(self, s):
        rows = self.__dict__["inner"](s)
        confidence = s.draft_logits.float().softmax(dim=-1).amax(dim=-1)[0].tolist()
        self.__dict__["rounds"].append({
            "start": int(s.start), "chain": s.block_ids[0].tolist(),
            "rows": None if rows is None else rows.tolist(), "confidence": [round(c, 3) for c in confidence]})
        return rows


def leading(row, truth):
    """Tokens of the row after its first token that the target accepts, in order."""
    count = 0
    while count + 1 < len(row) and count < len(truth) and row[count + 1] == truth[count]:
        count += 1
    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--adapter-dir", default=os.path.expanduser("~/specdec-ckpt"))
    parser.add_argument("--layer", default="opd-r1", help="the saved one-layer second drafter (warm-NAME.pt)")
    parser.add_argument("--questions", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=400)
    args = parser.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    target, draft, tokenizer = load_transformers_models("Qwen/Qwen3-4B", find_drafter("opd"), device)
    stops = stop_token_ids(target, tokenizer)
    adapters = attach_adapters(draft, rank=16)
    for adapter in adapters:
        adapter.fast = True
    trainers, _ = build_trainers("plain", draft, adapters, args.adapter_dir)
    second = make_method(f"restart4n~{args.layer}", args.adapter_dir, draft)
    tail = getattr(second, "alternative_tail", None)

    def words(ids):
        return [tokenizer.decode([token]) for token in ids if token >= 0]

    def text(ids):
        return tokenizer.decode([token for token in ids if token >= 0])

    def decode(improver, prompt, follow=None):
        trainers["plain"].begin()
        clock = []
        result = dflash_generate_redraft(draft, target, prompt, args.max_new_tokens, stops, improver=improver,
                                         block_size=16, return_stats=True, round_clock=clock, follow=follow)
        return result, clock

    questions = bench_prompts(tokenizer, ["gsm8k"], args.questions, "off")
    found, summary = [], []
    warmed = False
    for name, number, prompt_ids, prompt_length, _ in questions:
        prompt = prompt_ids.long().to(device)[None]
        if not warmed:
            decode(None, prompt)
            decode(Spy(second), prompt)
            warmed = True
        plain, plain_clock = decode(None, prompt)
        spy = Spy(second)
        mine, mine_clock = decode(spy, prompt, follow=plain.output_ids)
        out = plain.output_ids[0].tolist()
        same = mine.output_ids[0].tolist() == out
        summary.append({"question": number, "tokens": len(out) - prompt_length, "same_text": same,
                        "plain_rounds": len(plain_clock), "plain_seconds": round(plain_clock[-1][2], 3),
                        "dlayer_rounds": len(mine_clock), "dlayer_seconds": round(mine_clock[-1][2], 3)})
        for index, record in enumerate(spy.rounds):
            start, chain = record["start"], record["chain"]
            truth = out[start + 1 : start + 1 + 40]
            if len(truth) < 16:
                continue
            first = leading(chain, truth)
            branches = []
            for row in record["rows"] or []:
                split = next((at for at in range(min(len(row), len(chain))) if row[at] != chain[at]), len(chain))
                if split < 1 or split >= len(chain):
                    continue
                if tail is not None:
                    row = row[: split + 1 + tail]
                row = row[: next((at for at, token in enumerate(row) if token < 0), len(row))]     # -1: nothing written
                branches.append({"split": split, "row": row, "accepted": leading(row, truth)})
            if not branches:
                continue
            best = max(branches, key=lambda b: b["accepted"])
            produced = mine_clock[index][1] if index < len(mine_clock) else None
            found.append({"question": number, "round": index, "start": start, "first": first, "best": best["accepted"],
                          "gain": best["accepted"] - first, "produced": produced, "record": record,
                          "branches": branches, "truth": truth, "context": out[max(prompt_length, start - 40) : start + 1],
                          "prompt": tokenizer.decode(prompt_ids[:prompt_length].tolist())})
        print(json.dumps(summary[-1]), flush=True)

    found.sort(key=lambda f: (-f["gain"], f["start"]))
    lines = []
    for entry in found[:6]:
        record = entry["record"]
        chain = record["chain"]
        lines += ["=" * 100, f"question {entry['question']}, round {entry['round']}, {entry['start']} tokens into the text",
                  "", "QUESTION:", entry["prompt"].strip(), "", "TEXT SO FAR (last 40 tokens): " + repr(text(entry["context"])),
                  "", "FIRST DRAFT (what plain DFlash checks; position: token, drafter confidence):"]
        lines += [f"  {at:2d}: {word!r}  ({record['confidence'][at - 1]:.2f})" for at, word in enumerate(words(chain[1:]), 1)]
        lines += [f"  target accepts {entry['first']} of these: {text(chain[1 : 1 + entry['first']])!r}", "",
                  "WHAT THE TARGET ACTUALLY WRITES NEXT: " + repr(text(entry["truth"][:20])), "",
                  "DLAYER'S BRANCHES (at its 4 likely breaks):"]
        for branch in entry["branches"]:
            row, split = branch["row"], branch["split"]
            lines += [f"  break at position {split}: first draft had {text([chain[split]])!r}, "
                      f"DLayer swapped in {text([row[split]])!r}",
                      f"    branch: {text(row[1:])!r}",
                      f"    target accepts {branch['accepted']}: {text(row[1 : 1 + branch['accepted']])!r}"]
        lines += ["", f"RESULT: plain DFlash accepts {entry['first']} draft tokens this round, DLayer {entry['best']} "
                  f"(the round produced {entry['produced']} tokens, counting the target's own next token)", ""]
    totals = {key: sum(s[key] for s in summary) for key in ("tokens", "plain_rounds", "plain_seconds", "dlayer_rounds", "dlayer_seconds")}
    lines += ["=" * 100, "WHOLE ANSWERS: " + json.dumps(summary), "TOTALS: " + json.dumps(totals),
              f"tokens per round: plain {totals['tokens'] / totals['plain_rounds']:.2f}, "
              f"DLayer {totals['tokens'] / totals['dlayer_rounds']:.2f}"]
    os.makedirs(args.results_dir, exist_ok=True)
    with open(os.path.join(args.results_dir, "demo.txt"), "w") as handle:
        handle.write("\n".join(lines) + "\n")
    with open(os.path.join(args.results_dir, "rounds.json"), "w") as handle:
        json.dump({"summary": summary, "best": found[:20]}, handle)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
