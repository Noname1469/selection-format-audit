"""Verify the overlap results by direct enumeration. Standard library only."""

import csv
from collections import Counter
import itertools as it
import json
from pathlib import Path

ROOT = Path(__file__).parent
if not __debug__:
    raise SystemExit("Assertions are needed. Do not use -O.")


def crossings():
    with (ROOT / "panel.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    answer = json.loads((ROOT / "statistics.json").read_text(encoding="utf-8"))["skywork"]
    assert len(rows) == 12480
    counts = {k: Counter() for k in (2, 3, 4)}
    table = Counter()
    groups = {g: set() for g in ("M", "B")}
    items = {g: set() for g in ("M", "B")}
    for start in range(0, len(rows), 4):
        pool = rows[start : start + 4]
        assert len({(x["item"], x["pool"]) for x in pool}) == 1
        score = {
            a: [float(row["skywork_" + a]) for row in pool] for a in ("H", "M", "B", "CH", "CM")
        }
        rank = tuple(int(row["tie"]) for row in pool)

        def winner(positions, focal, arm, rivals, priority):
            return max(
                positions, key=lambda p: (score[arm if p == focal else rivals][p], -priority[p])
            )

        for i in range(4):
            for k, counter in counts.items():
                for js in it.combinations([p for p in range(4) if p != i], k - 1):
                    positions = (i,) + js
                    diffs = {}
                    for g in ("M", "B"):
                        w = {a: int(winner(positions, i, a, g, rank) == i) for a in score}
                        gain = w["H"] - w["M"]
                        diffs[g] = gain
                        counter[g] += int(gain == 1)
                        counter["D_" + g] += gain - w["CH"] + w["CM"]
                        if k == 4 and gain == 1:
                            groups[g].add(start)
                            items[g].add(pool[i]["item"])
                            if g == "M":
                                assert w["B"]
                            else:
                                assert winner(positions, i, "M", "M", rank) == i
                    counter["both"] += int(diffs["M"] == diffs["B"] == 1)
                    counter["n"] += 1
                    if k == 4:
                        table[diffs["M"], diffs["B"]] += 1
                        for perm in it.permutations(range(4)):
                            assert not all(
                                winner(positions, i, "M", g, perm) != i
                                and winner(positions, i, "H", g, perm) == i
                                for g in ("M", "B")
                            )
    for k, c in counts.items():
        data = answer["sizes"][str(k)]
        assert (c["n"], c["M"], c["B"], c["both"]) == tuple(
            data[t] for t in ("n", "gained_M", "gained_B", "both")
        )
        assert all(round(100 * c["D_" + g] / c["n"], 8) == data["D" + g] for g in ("M", "B"))
        print("Pool size", k, "decisions", c["n"], "gains M/B/shared", c["M"], c["B"], c["both"])
    assert [[table[m, b] for b in (-1, 0, 1)] for m in (-1, 0, 1)] == answer["joint_crossings"]
    for label, store in [("pool", groups), ("item", items)]:
        sizes = [len(store["M"]), len(store["B"]), len(store["M"] & store["B"])]
        assert sizes == answer["transfer"]["gain_units"][label]
        print(label, "gains M/B/shared", *sizes)
    print("All four-way placements verified under 24 shared tie orders per pool.")


if __name__ == "__main__":
    crossings()
