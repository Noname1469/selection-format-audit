"""Check all archived text inputs without tokenizers or model weights."""

import csv, json, hashlib, gzip
from pathlib import Path
from inference import CFG, ARMS, decorate, prompts, rendered, sha, need

ROOT = Path(__file__).parent


def dataset():
    questions = json.loads((ROOT / "questions.json").read_text(encoding="utf-8"))
    with gzip.open(ROOT / "solutions.jsonl.gz", "rt", encoding="utf-8") as f, (
        ROOT / "panel.csv"
    ).open(encoding="utf-8", newline="") as g:
        for index, (line, row) in enumerate(zip(f, csv.DictReader(g), strict=True)):
            x = json.loads(line)
            cid = "acl03-v500/test/{item}/{pool}/{pos}".format(**row)
            task = dict(
                index=index,
                cid=cid,
                question=questions[row["item"]]["question"],
                seed=int(sha("sample/" + cid)[:8], 16),
                slot_seed=int(sha("slot/" + cid)[:8], 16),
            )
            yield task, x, row


def verify():
    hashes = {k: hashlib.sha256() for k in ("qwen", "skywork", "mistral")}
    counts = dict.fromkeys(hashes, 0)

    def add(key, text):
        hashes[key].update(bytes.fromhex(sha(text)))
        counts[key] += 1

    for task, x, row in dataset():
        q = task["question"]
        add("qwen", prompts(q, CFG))
        if row["reason"] in ("numeric", "slot_unknown"):
            add("qwen", prompts(q, CFG, x["explanation"]))
        body = x["explanation"] + "\n\nFinal answer: " + row["slot"]
        need(sha(body) == x["body_sha256"], "Body mismatch")
        for model in ("skywork", "mistral"):
            for arm in ARMS:
                add(model, rendered(model, q, decorate(arm, body, CFG["headers"]["P"])))
    measured = {key: dict(n=counts[key], sha256=value.hexdigest()) for key, value in hashes.items()}
    recorded = json.loads((ROOT / "render_checks.json").read_text())
    need(measured == recorded, "Recorded and reconstructed prompts differ")
    print("Rendered input digests matched", counts)


if __name__ == "__main__":
    verify()
