# Best-of-four selection under controlled header edits

This repository reproduces a paired evaluation of ranking decisions. Each scorer reads one mathematical solution at a time. We change a short header, reuse the exact same solution text and compare its score with the scores of three competitors. Changing the competitors' headers changes the threshold for winning. It never changes the focal score.

The data cover 1,040 fixed GSM8K test items, 3,120 pools, 12,480 focal positions and 199,680 observed scores. Each problem contributes three pools of four solutions. Every position serves once as the focal position in a pool.

## Reproduce the analysis

Use a clean Python 3.12 environment. The offline checks run with Python 3.11 or later. Installation of dependencies is separate from replay. From the repository root run

```bash
python -m pip install -r requirements.txt
python -B reproduce.py
```

The second command runs on CPU, makes no network requests and uses a temporary copy. It verifies the file hashes, reconstructs the inputs, recomputes all numerical outputs, reruns the overlap check without NumPy and regenerates two vector figures. Expect `REPLAY PASS` on success. For a standard-library-only verification of the released panel and the reported overlap, run

```bash
python -B check_panel.py
python -B verify_inputs.py
python -B check_crossings.py
```

To write fresh estimates and plots to a working copy, run `python replay.py` and `python figures.py` in that order. These commands replace derived outputs in that copy. The input panel stays unchanged. Python 3.12, NumPy 2.3.5 and Matplotlib 3.10.8 were used for the packaged analysis. Exact PDF bytes can vary with the installed font and rendering libraries.

## Three ordered comparisons

| Skywork comparison | Estimate in percentage points | 95% problem bootstrap interval |
|---|---:|---:|
| High versus hidden, adjusted for the generic label change, with hidden rivals | +10.54 | [9.62, 11.53] |
| First contrast minus its value with bare rivals | +7.88 | [6.88, 8.93] |
| Adding high confidence to a bare answer with bare rivals | -11.25 | [-11.79, -10.71] |

The decision order was fixed locally before the run. There was no external preregistration. The second interval has a half-width of 1.03 points, slightly above the one-point precision target. The sign criterion is separate. Rival-format overlap, smaller-pool comparisons and the leave-one-problem-out score translation are exploratory.

The first, unadjusted high-versus-hidden comparison changes the winner 1,363 times. In 943 of those cases the recorded number stays the same. The direction of a change in key agreement remains unidentified under unrestricted completion of the 3,471 missing readouts. Selection frequency is distinct from answer accuracy.

## Where to look

| File | Contents |
|---|---|
| `panel.csv` | One row per candidate with the 16 scores, tie rank, duplication and outcome fields |
| `questions.json`, `solutions.jsonl.gz` | Problem texts, numerical keys, generated explanations and body digests |
| `study_plan.json`, `settings.json`, `snapshots.json` | Frozen configuration, header strings, model revisions and checkpoint file checksums |
| `render_checks.json`, `timings.json` | Aggregate input digests and recorded call times |
| `replay.py`, `by_item.csv`, `statistics.json` | Selection calculations, integer contributions and all numerical summaries |
| `check_panel.py`, `verify_inputs.py`, `check_crossings.py` | Structural, textual and placement-level checks |
| `figures.py`, `figures/` | Vector graphics and their generator |
| `inference.py`, `verify_gpu.py` | Optional local inference comparison with the frozen outputs |
| `METHODS.md` | Data dictionary, assumptions, replication commands and output mapping |

## Provenance and license

The original code and documentation are available under the [MIT license](LICENSE). The [GSM8K source](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c) is credited to Cobbe et al. (2021). Its [original MIT notice](LICENSE_GSM8K.txt) is included. Generated explanations may be wrong. They are model outputs for analysis. No model weights are distributed. Model terms and versions are listed in [the methods](METHODS.md).

Generative assistance was used for implementation, debugging, documentation and exploratory analysis. The scores are measurements from the recorded model calls. The numerical replay runs deterministically on the supplied data.
