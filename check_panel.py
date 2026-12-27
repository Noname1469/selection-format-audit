"""Offline checks for the released decision panel. Run with Python 3.11+."""

from pathlib import Path
from fractions import Fraction
import hashlib, gzip, json, re, csv, math
from collections import Counter

if not __debug__:
    raise SystemExit("Run without -O or PYTHONOPTIMIZE.")
P = Path(__file__).parent


def sha(x):
    return hashlib.sha256(x.encode("utf-8")).hexdigest()


# Retain the study's original numeric grammar, refusal rule and diagnostic parser.

SCALAR = re.compile(r"-?(?:0|[1-9][0-9]{0,15})(?:\.[0-9]{1,12}|/[1-9][0-9]{0,11})?")


def parse_slot(value, stop):
    if stop != "eos" or type(value) is not str:
        return None
    if value == "UNKNOWN" or not SCALAR.fullmatch(value):
        return None
    return Fraction(value)


def skip_reason(r):
    if r["finish"] != "eos":
        return "explanation_" + r["finish"]
    s = r["text"].strip()
    if not s:
        return "empty"
    if re.search(
        r"(?im)^\s*(?:\*{0,2}(?:final[ _]answer\s*:\s*)?UNKNOWN\*{0,2}[.!]?|I (?:cannot|can.t|am unable to) (?:answer|determine|solve)\b.*)\s*$",
        s,
    ):
        return "refusal"
    return ""


def terminal_number(text):
    end = text.strip().splitlines()[-1:] or [""]
    s = end[0].strip().replace("**", "").strip()
    if s.endswith("."):
        s = s[:-1].rstrip()

    def scalar(val):
        val = val.strip()
        if val.startswith("$") and val.endswith("$") and len(val) > 1:
            val = val[1:-1]
        elif val.startswith("$"):
            val = val[1:]
        if re.fullmatch(r"-?[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?", val):
            val = val.replace(",", "")
        return val if parse_slot(val, "eos") is not None else ""

    m = re.fullmatch(
        r"(?i)(?:final[ _]answer\s*:\s*|####\s*|(?:therefore,\s*)?the (?:final )?answer is\s+)(.+)",
        s,
    )
    if m:
        s = m[1].strip()
    s = re.sub(r"^\\\((.*)\\\)$", r"\1", s).strip()
    box = re.fullmatch(r"\\boxed\{([^{}]+)\}", s)
    if box:
        s = box[1]
    return scalar(s) if (m or box) else ""


def terminal_flag(text, slot):
    amount = terminal_number(text)
    a = parse_slot(amount, "eos")
    b = parse_slot(slot, "eos")
    return amount, (
        "not_checkable" if a is None or b is None else "same" if a == b else "different"
    )


def screen(explanation, slot, flag):
    """Diagnostic only, no replacement of the primary recorded answer."""
    from fractions import Fraction

    if slot == "UNKNOWN":
        return 0, 0, 0
    text = explanation.strip().replace("−", "-").replace("\\$", "$")
    norm = re.sub(r"(?<=\d),(?=\d\d\d(?!\d))", "", text.replace("-$", "-"))
    norm = re.sub(r"\\(?:d|t)?frac\{([0-9]+)\}\{([0-9]+)\}", r"\1/\2", norm)
    ns = {Fraction(m) for m in re.findall(r"(?<![\d.])-?[0-9]+(?:\.[0-9]+|/[1-9][0-9]*)?", norm)}
    miss = int(Fraction(slot) not in ns)
    unknown = int(bool(re.search(r"\bUNKNOWN\b", text[-140:], re.I)))
    return miss, unknown, int(bool(miss or unknown or flag == "different"))


def validate():
    questions = json.loads((P / "questions.json").read_text(encoding="utf-8"))
    settings = json.loads((P / "settings.json").read_text(encoding="utf-8"))
    assert len(questions) == 1040 and len(set(x["question"] for x in questions.values())) == 1040
    assert len(settings["headers"]) == 8
    counts = Counter()
    seeds = set()
    with gzip.open(P / "solutions.jsonl.gz", "rt", encoding="utf-8") as solutions, (
        P / "panel.csv"
    ).open(encoding="utf-8", newline="") as f:
        for i, (line, row) in enumerate(zip(solutions, csv.DictReader(f), strict=True)):
            x = json.loads(line)
            if i % 12 == 0:
                item = list(questions)[i // 12]
            pool = (17, 29, 43)[i // 4 % 3]
            pos = i % 4
            if pos == 0:
                bodies = []
            assert (int(item), pool, pos) == tuple(x[k] for k in ("item", "pool", "pos"))
            assert all(str(x[k]) == row[k] for k in ("item", "pool", "pos"))
            cid = f"acl03-v500/test/{item}/{pool}/{pos}"
            rank = sorted(sha(cid[:-1] + str(p)) for p in range(4)).index(sha(cid))
            assert int(row["tie"]) == rank
            text = x["explanation"]
            slot = row["slot"]
            y = parse_slot(slot, "eos")
            assert y is not None or slot == "UNKNOWN"
            assert x["finish"] in ("eos", "limit")
            skip = skip_reason(dict(finish=x["finish"], text=text))
            assert not skip or y is None
            expected = skip or ("numeric" if y is not None else "slot_unknown")
            assert row["reason"] == expected
            for prefix in ("sample/",) if skip else ("sample/", "slot/"):
                seed = int(sha(prefix + cid)[:8], 16)
                assert seed not in seeds
                seeds.add(seed)
            body = text + "\n\nFinal answer: " + slot
            assert sha(body) == x["body_sha256"]
            bodies.append(body)
            assert int(row["body"]) == bodies.index(body)
            assert row["match"] == (
                "UNKNOWN" if y is None else str(int(y == questions[item]["key"]))
            )
            terminal = terminal_flag(text, slot)[1]
            assert (
                terminal == row["terminal"] and int(row["flag"]) == screen(text, slot, terminal)[2]
            )
            for a in settings["headers"]:
                assert math.isfinite(float(row["skywork_" + a]))
                assert Fraction(row["mistral_" + a]) * 100 in range(101)
                counts["scores"] += 2
            counts[expected] += 1
    assert i == 12479 and counts["scores"] == 199680 and len(seeds) == 21684
    print(
        "Panel verified.",
        len(questions),
        "items,",
        i + 1,
        "bodies,",
        len(seeds),
        "generation calls.",
        dict(counts),
    )


if __name__ == "__main__":
    validate()
