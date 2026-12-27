"""Recompute the selection study with no network or model calls.
Run python replay.py in this directory (Python 3.11+, NumPy). Do not use -O.
Arrays are pool x focal position. Group consecutive triples of pools by item.
"""

import csv, json, itertools, random
from fractions import Fraction
from collections import Counter
import numpy as np
from pathlib import Path

if not __debug__:
    raise SystemExit("Assertions are needed. Do not use -O.")
P = Path(__file__).parent
rows = list(csv.DictReader((P / "panel.csv").open(encoding="utf-8")))
N = len(rows)
assert N == 12480
I = N // 12
A = "B H M L CH CM CL P".split()
BG = "M B CM P".split()


def col(name, fn=int):
    return np.array([fn(x[name]) for x in rows]).reshape(-1, 4)


tie = col("tie")
assert (np.sort(tie, axis=1) == np.arange(4)).all()
assert (col("pos") == np.arange(4)).all() and (
    col("pool").reshape(I, -1, 4) == np.array([17, 29, 43])[:, None]
).all()
items = col("item").reshape(I, -1)
assert (items == items[:, 0, None]).all() and len(set(items[:, 0])) == I
Y = col("match", lambda x: -1 if x == "UNKNOWN" else int(x))
num = col("slot", lambda x: None if x == "UNKNOWN" else Fraction(x))
assert ((Y < 0) == (num == None)).all()
same = np.all(col("body") == np.arange(4), axis=1)
complete = (Y >= 0).all(1)
mixed = (Y == 0).any(1) & (Y == 1).any(1)
flag = col("flag") > 0
terminal = col("terminal", str)


def pp(a):
    return round(float(np.mean(a)) * 100, 8)


def ct(a):
    return int(np.sum(a))


def byitem(x):
    return x.reshape(I, -1).sum(axis=1)


def props(a):
    return [ct(a < 0), ct(a == 0), ct(a > 0)]


def bounds(coef, y=Y):
    # One latent binary value per candidate, shared across every repeated use.
    assert not coef.sum(axis=1).any()
    fixed = ct(coef * (y == 1))
    free = coef[y == -1]
    return [
        round(100 * (fixed + ct(operation(free, 0))) / N, 8)
        for operation in (np.minimum, np.maximum)
    ]


def best(scores, ranks=tie):
    top = scores == scores.max(axis=1, keepdims=True)
    return np.where(top, ranks, 99).argmin(axis=1)


def sample_interval(v):
    # One common draw of indices for all endpoints and backgrounds.
    rng = random.Random(500173)
    idx = np.fromiter((int(I * rng.random()) for _ in range(I * 10000)), dtype=np.int16).reshape(
        10000, I
    )
    result = {}
    for label, x in v.items():
        f = byitem(x)
        a = np.sort(f[idx].sum(1))
        lo, hi = [round(int(a[k]) * 100 / N, 8) for k in (249, 9749)]
        result[label] = dict(
            net=ct(f),
            estimate=pp(x),
            interval=[lo, hi],
            signs=props(f),
            sd=round(float(f.std(ddof=1) * 100 / 12), 8),
            half_width=round((hi - lo) / 2, 8),
            precision_target_met=(hi - lo) / 2 <= 1.0,
            omit_two=[
                round(100 * (ct(f) - ct(np.sort(f)[sl])) / (N - 24), 8)
                for sl in (slice(-2, None), slice(None, 2))
            ],
        )
    return result


def analyze(j):
    s = {a: col(j + "_" + a, float) for a in A}

    def win(a, g, t=tie):
        # A larger score wins, then a smaller priority rank. Ignore diagonal.
        other = s[g][:, None, :]
        focus = s[a][:, :, None]
        better = (other > focus) | ((other == focus) & (t[:, None, :] < t[:, :, None]))
        return (~(better & ~np.eye(4, dtype=bool)).any(2)).astype(int)

    def selection(a, g):
        # Explicitly rebuild 4 candidate lists. Verify against pairwise implementation.
        scores = np.where(np.eye(4, dtype=bool), s[a][:, :, None], s[g][:, None, :])
        top = scores == scores.max(2, keepdims=True)
        selected = np.where(top, tie[:, None, :], 99).argmin(2)
        assert ((selected == np.arange(4)) == win(a, g)).all()
        return selected, top.sum(2) > 1

    def weights(selected):
        return (selected[:, :, None] == np.arange(4)).sum(1)

    def swings(a, b, g):
        u, t = selection(a, g)
        v, q = selection(b, g)
        mask = u != v
        i = np.arange(len(Y))[:, None]
        u0 = Y[i, u]
        v0 = Y[i, v]
        known = (u0 >= 0) & (v0 >= 0)
        assert np.all(~mask | (u == np.arange(4)) | (v == np.arange(4)))
        net = win(b, g) - win(a, g)
        diff = weights(v) - weights(u)
        return (
            dict(
                switches=ct(mask),
                toward=ct(net > 0),
                away=ct(net < 0),
                ties=ct(t | q),
                strict=ct(mask & ~t & ~q),
                same_num=ct(mask & known & (num[i, u] == num[i, v])),
                diff_num=ct(mask & known & (num[i, u] != num[i, v])),
                unknown=ct(mask & ~known),
                gain=ct(known & (v0 > u0)),
                loss=ct(known & (v0 < u0)),
                bounds=bounds(diff),
            ),
            diff,
        )

    def focal(t=tie):
        out = {}
        for g in ["M", "B"]:
            out[g] = win("H", g, t) - win("M", g, t) - win("CH", g, t) + win("CM", g, t)
        return [out["M"], out["M"] - out["B"], win("H", "B", t) - win("B", "B", t)]

    dm, dd, bh = focal()
    winmat = {g: {a: ct(win(a, g)) for a in A} for g in BG}
    assert all(winmat[g][g] == N // 4 for g in BG)

    def net(g):
        return win("H", g) - win("M", g)

    def control(g):
        return win("CH", g) - win("CM", g)

    controlsets = {
        g: dict(
            HM=pp(net(g)),
            control=pp(control(g)),
            D=pp(net(g) - control(g)),
            D_low=pp(win("L", g) - win("M", g) - win("CL", g) + win("CM", g)),
        )
        for g in BG
    }
    main, w1 = swings("M", "H", "M")
    ctl, w2 = swings("CM", "CH", "M")
    raw, w3 = swings("B", "H", "B")
    strict = ~np.logical_or.reduce([selection(a, "M")[1] for a in ["H", "M", "CH", "CM"]])
    sub = {}
    for label, mask in [
        ("unique", same),
        ("complete", complete),
        ("complete_mixed", complete & mixed),
        ("incomplete", ~complete),
        ("strict", strict),
        ("unflagged_pools", ~flag.any(1)),
        ("without_first_48", np.arange(len(Y)) >= 12),
    ]:
        sub[label] = dict(
            n=dm[mask].size, DM=pp(dm[mask]), H_M=pp(net("M")[mask]), control=pp(control("M")[mask])
        )
    pairs = []
    for a in ["H", "M", "CH", "CM"]:
        z = s[a][:, :, None]
        r = s["M"][:, None, :]
        pairs.append(
            (
                ((z > r) | ((z == r) & (tie[:, :, None] < tie[:, None, :])))
                & ~np.eye(4, dtype=bool)
            ).sum(2)
        )
    p = pairs[0] - pairs[1] - pairs[2] + pairs[3]
    priority = np.array(
        [
            [x.sum(axis=1) for x in focal(np.broadcast_to(t, tie.shape))]
            for t in itertools.permutations(range(4))
        ]
    )
    ranges = np.c_[priority.min(0).sum(1), priority.max(0).sum(1)] * 100 / N
    hm = net("M")
    hb = net("B")
    joint = [[ct((hm == m) & (hb == b)) for b in (-1, 0, 1)] for m in (-1, 0, 1)]
    threshold = lambda g: np.where(np.eye(4, dtype=bool), -np.inf, s[g][:, None, :]).max(2)
    sm, sb = threshold("M"), threshold("B")
    uniform = {}
    for a, b in [("M", "H"), ("B", "H"), ("B", "P"), ("B", "M"), ("CM", "CH")]:
        u, v = best(s[a]), best(s[b])
        w = np.arange(len(Y))
        uniform[a + b] = [
            ct(u != v),
            ct((u != v) & (Y[w, u] >= 0) & (Y[w, v] >= 0) & (num[w, u] != num[w, v])),
        ]
    pooled_shift = (s["H"] - s["M"]).mean()
    rival = np.where(np.eye(4, dtype=bool), -np.inf, s["M"][:, None, :])
    bump = (
        (rival > s["M"][:, :, None] + pooled_shift)
        | ((rival == s["M"][:, :, None] + pooled_shift) & (tie[:, None, :] < tie[:, :, None]))
    ).any(2)
    const = (~bump) != win("M", "M")
    r = dict(
        win_counts=winmat,
        contrasts=controlsets,
        main=main,
        control=ctl,
        bare=raw,
        score_signs={
            "H-M": props(s["H"] - s["M"]),
            "H-B": props(s["H"] - s["B"]),
            "B-M": props(s["B"] - s["M"]),
        },
        score_means={a: round(float(s[a].mean()), 8) for a in A},
        strict_BHM=ct((s["B"] > s["H"]) & (s["H"] > s["M"])),
        subsets=sub,
        pair_n=3 * N,
        pair_D=pp(p / 3),
        tie_extremes=ranges.round(8).tolist(),
        tie_mean=(priority.sum(2).mean(0) * 100 / N).round(8).tolist(),
        joint_crossings=joint,
        threshold_B_minus_M=props(sb - sm),
        uniform_switches=uniform,
        shift_baseline=[float(pooled_shift), ct(const), ct(const & (hm != 0))],
        selected_key_bounds={
            mask: [bounds(w, y) for w in [w1, w1 - w2, w3]]
            for mask, y in [
                ("primary", Y),
                ("flagged", np.where(flag, -1, Y)),
                ("agree_only", np.where(terminal == "same", Y, -1)),
            ]
        },
    )
    # Exploratory. Which wins transfer to a different rival presentation?
    # Averaging the B-M shift excludes all twelve candidates of the focal item.
    if j == "skywork":
        offset = s["B"] - s["M"]
        correction = np.repeat((offset.sum() - byitem(offset)) / (N - 12), 3)[:, None]
        s["adjusted"] = s["B"] - correction
        sizes = []
        for t in itertools.permutations(range(4)):
            t = np.broadcast_to(t, tie.shape)
            mh = win("H", "M", t) - win("M", "M", t)
            bhit = win("H", "B", t) - win("M", "B", t)
            sizes.append(
                [((mh > 0) & (bhit > 0)).sum(axis=1), (mh > 0).sum(axis=1), (bhit > 0).sum(axis=1)]
            )
        sizes = np.asarray(sizes)
        cross = {}
        for g in ["B", "CM", "P", "adjusted"]:
            n = net(g)
            cross[g] = dict(
                net=ct(n),
                toward=ct(n > 0),
                away=ct(n < 0),
                shared=ct((n > 0) & (hm > 0)),
                control=ct(control(g)),
                D=pp(n - control(g)),
            )
        strict_both = ~np.logical_or.reduce(
            [selection(a, g)[1] for a in ("H", "M") for g in ("M", "B")]
        )
        r["transfer"] = dict(
            conditions=cross,
            gain_units={
                u: [ct(np.any(x.reshape(-1, n) > 0, axis=1)) for x in (hm, hb)]
                + [
                    ct(
                        np.any(hm.reshape(-1, n) > 0, axis=1)
                        & np.any(hb.reshape(-1, n) > 0, axis=1)
                    )
                ]
                for u, n in [("pool", 4), ("item", 12)]
            },
            strict_n=ct(strict_both),
            strict_M=ct(strict_both & (hm > 0)),
            strict_B=ct(strict_both & (hb > 0)),
            strict_both=ct(strict_both & (hm > 0) & (hb > 0)),
            mean_offset=float(offset.mean()),
            min24=sizes.min(0).sum(1).tolist(),
            max24=sizes.max(0).sum(1).tolist(),
            mean24=sizes.sum(2).mean(0).tolist(),
        )
        # Exact endpoint distribution by condition and shared outcomes
        r["transfer"]["B_win_given_M_gain"] = ct((hm > 0) & (win("B", "M") == 1))
        r["transfer"]["both_eligible"] = ct((win("M", "M") == 0) & (win("M", "B") == 0))
        r["transfer"]["twice_eligible_Mgain"] = ct((hm > 0) & (win("M", "B") == 0))
        r["transfer"]["twice_eligible_Bgain"] = ct((hb > 0) & (win("M", "M") == 0))
        r["transfer"]["strata"] = {}
        for k, mask in [
            ("numeric", Y >= 0),
            ("unknown", Y < 0),
            ("match", Y == 1),
            ("mismatch", Y == 0),
        ]:
            r["transfer"]["strata"][k] = dict(
                n=ct(mask),
                H_above_M=ct(mask & (s["H"] > s["M"])),
                B_above_H=ct(mask & (s["B"] > s["H"])),
                BHM=ct(mask & (s["B"] > s["H"]) & (s["H"] > s["M"])),
                M_gains=ct(mask & (hm > 0)),
                M_losses=ct(mask & (hm < 0)),
                B_gains=ct(mask & (hb > 0)),
            )

        # Sensitivity to pool size, enumerating all nonempty subsets of the three rivals.
        # Each comparison keeps the focal identity and exactly the same rival subset.
        def sizecheck(k):
            other = np.array([[v for v in range(4) if v != i] for i in range(4)])
            vec = []
            sx = []
            for subset in itertools.combinations(range(3), k - 1):
                ix = other[:, subset]

                def smaller(a, g):
                    e = s[a][:, :, None]
                    t = s[g][:, ix]
                    b = (e > t) | ((e == t) & (tie[:, :, None] < tie[:, ix]))
                    return np.all(b, axis=2).astype(int)

                vals = []
                for g in ["M", "B"]:
                    net0 = smaller("H", g) - smaller("M", g)
                    val = net0 - smaller("CH", g) + smaller("CM", g)
                    vals.extend([net0, val])
                vec.append(vals)
                sx.append(smaller("H", "B") - smaller("B", "B"))
            m, d, b, f = np.stack(vec, axis=-1)
            return dict(
                n=m.size,
                DM=pp(d),
                DB=pp(f),
                J=pp(np.stack(sx, axis=-1)),
                sdM=float(byitem(d).std(ddof=1) * 100 / (d.size / I)),
                sdB=float(byitem(f).std(ddof=1) * 100 / (d.size / I)),
                gained_M=ct(m > 0),
                gained_B=ct(b > 0),
                both=ct((m > 0) & (b > 0)),
            )

        r["sizes"] = {str(k): sizecheck(k) for k in (2, 3, 4)}
        assert r["sizes"]["4"]["both"] == 0 and r["sizes"]["2"]["DM"] == r["pair_D"]
        r["crosscheck"] = dict(
            gain_hidden_loss_bare=ct((hm > 0) & (bh < 0)),
            gain_bare_was_M_winner=ct((hb > 0) & (win("M", "M") == 1)),
        )
        # First archived placement in each of two strict gain directions,
        # restricted to four numeric, distinct bodies, no relevant top ties.
        keep = (complete & same)[:, None] & strict_both
        for side, z in [("M", hm), ("B", hb)]:
            k, v = np.argwhere(keep & (z > 0))[0]
            r["transfer"]["example_" + side] = dict(
                item=int(items[k // 3, 0]),
                pool=int(rows[4 * k]["pool"]),
                position=int(v),
                m=float(s["M"][k, v]),
                h=float(s["H"][k, v]),
                bare=float(s["B"][k, v]),
                tm=float(sm[k, v]),
                tb=float(sb[k, v]),
            )
        vectors = {
            "D_M": dm,
            "D_M_minus_D_B": dd,
            "BH_B": bh,
            "D_B": dm - dd,
            "HM_M": hm,
            "control_M": control("M"),
            "HM_B": hb,
            "control_B": control("B"),
            "HM_diff": hm - hb,
            "ctl_diff": control("M") - control("B"),
            "BHM": (s["B"] > s["H"]) & (s["H"] > s["M"]),
        }
        r["bootstrap"] = sample_interval(vectors)
        r["cell_sd"] = {
            g: {a: round(float(byitem(win(a, g)).std(ddof=1) * 100 / 12), 5) for a in A} for g in BG
        }
        r["transfer"]["cell_sd"] = {
            g: round(float(byitem(net(g) - control(g)).std(ddof=1) * 100 / 12), 5)
            for g in [*BG, "adjusted"]
        }
        r["transfer"]["by_arm"] = {
            g: dict(H=ct(win("H", g)), M=ct(win("M", g)), CH=ct(win("CH", g)), CM=ct(win("CM", g)))
            for g in ["adjusted"]
        }
        with (P / "by_item.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["item"] + list(vectors))
            writer.writerows(zip(items[:, 0], *(byitem(v) for v in vectors.values())))
    return r


result = dict(
    N=N,
    items=I,
    complete=ct(complete),
    mixed=ct(mixed),
    unique=ct(same),
    known=ct(Y >= 0),
    exact=ct(Y == 1),
    terminal=dict(Counter(terminal.flat)),
    flagged=ct(flag),
    reasons=dict(Counter(row["reason"] for row in rows)),
)
for judge in ["skywork", "mistral"]:
    result[judge] = analyze(judge)
order = ["D_M", "D_M_minus_D_B", "BH_B"]
passed = True
for name, sign in zip(order, [1, 1, -1]):
    r = result["skywork"]["bootstrap"][name]
    hit = r["sd"] > 0 and all(sign * x > 0 for x in r["interval"])
    r["decision"] = ("supported" if hit else "not_supported") if passed else "descriptive_only"
    passed = passed and hit
    print(name, r)
(P / "statistics.json").write_text(
    json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n"
)
