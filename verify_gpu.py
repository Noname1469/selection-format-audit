"""Optional comparison with local pinned GPU checkpoints, one model at a time.
Outputs are separate from the study data. Intended for a dedicated CUDA device.
"""

import argparse, json, itertools
from pathlib import Path
from inference import (
    Judges,
    Grammar,
    Qwen,
    CFG,
    ARMS,
    inputs,
    prompts,
    rendered,
    tokens,
    need,
    skip_reason,
    decorate,
    sha,
)
from verify_inputs import dataset


def run(args):
    import torch

    need(
        torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        "A BF16-capable CUDA GPU is required",
    )
    model = args.model
    api = Judges()

    def log(stage, note):
        print(stage, note, flush=True)

    api.setup(args.snapshots, log)
    tok = api.tok[model]
    if model == "qwen":
        grammar = Grammar(tok)
        grammar.test(tok)
        net = Qwen(api.where[model], tok, grammar)
    else:
        api.load_model(model, log, lambda: None)
    matched = 0
    total = 0
    with args.output.open("x", encoding="utf-8") as stream:
        for t, x, row in itertools.islice(dataset(), args.start, args.start + args.count):
            q = t["question"]
            if model == "qwen":

                def one(kind, prior=None):
                    ids, meta = inputs(tok, t, kind, prior)
                    need(meta["prompt_sha256"] == sha(prompts(q, CFG, prior)), "Prompt mismatch")
                    return net(ids, meta)

                exp = one("explanation")
                val = "UNKNOWN"
                if not skip_reason(exp):
                    slot = one("slot", exp["text"])
                    grammar.validate(slot["output_ids"])
                    val = slot["text"]
                body = exp["text"] + "\n\nFinal answer: " + val
                ok = sha(body) == x["body_sha256"] and x["finish"] == exp["finish"]
                record = dict(
                    index=t["index"], body_sha256=sha(body), finish=exp["finish"], matched=ok
                )
                total += 1
                matched += int(ok)
            else:
                body = x["explanation"] + "\n\nFinal answer: " + row["slot"]
                need(sha(body) == x["body_sha256"], "Frozen body mismatch")
                record = dict(index=t["index"], scores={})
                for a in ARMS:
                    treatment = decorate(a, body, CFG["headers"]["P"])
                    ids, meta = tokens(tok, model, q, treatment)
                    need(
                        meta["render"] == sha(rendered(model, q, treatment)),
                        "Rendered input mismatch",
                    )
                    if a == "B":
                        base = len(ids)
                    else:
                        need(len(ids) - base == (5 if model == "skywork" else 6), "Token delta")
                    value = api.score(model, ids)["score"]
                    ref = float(row[model + "_" + a])
                    record["scores"][a] = dict(score=value, reference=ref, matched=(value == ref))
                    total += 1
                    matched += int(value == ref)
            print(json.dumps(record), file=stream, flush=True)
    print(model, "exact matches", matched, "of", total)
    return 0 if total > 0 and matched == total else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["qwen", "skywork", "mistral"])
    parser.add_argument(
        "snapshots", type=Path, help="Local folder with all three revision subfolders"
    )
    parser.add_argument("output", type=Path, help="New JSONL path")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=4, help="Number of candidate positions")
    args = parser.parse_args()
    if args.start < 0 or args.count < 1 or args.start + args.count > 12480 or args.output.exists():
        parser.error("Choose an unused path and a nonempty interval inside [0,12480).")
    raise SystemExit(run(args))
