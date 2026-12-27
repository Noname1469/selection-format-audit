# Methods and file map

## Units and inputs

`item` is a zero-based line index into the unmodified [GSM8K test file](https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl), SHA-256 `3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14`. Of 1,319 items, 250 were reserved, 18 pending review, six quarantined for potential relatedness and five previously used. Each retained item belongs to a distinct registered family. Retain the supplied order for the bootstrap. The items were held out relative to protocol development. Pretraining exposure is unknown.

The Python reader `verify_inputs.dataset()` yields the task, an explanation record and its score row. The three `pool` labels 17, 29 and 43 index independent sampling streams. Candidate `pos` is 0 through 3. The string `acl03-v500/test/{item}/{pool}/{pos}` is the immutable input to the seed and tie functions. The first eight hex digits of SHA-256 after prefixing it with `sample/` or `slot/` give the respective integer seeds. Sorting the four unprefixed digests gives the tie rank, with zero favored.

`solutions.jsonl.gz` contains a single UTF-8 JSON object per candidate in panel order. Rebuild the body as `explanation + "\n\nFinal answer: " + slot` and check `body_sha256`. The column `body` gives the first identical position in that pool. `slot` contains a scalar or the literal `UNKNOWN`. A readout can disagree with the explanation. The `match` field is 1, 0 or `UNKNOWN` under exact rational comparison with the key. `reason` records an accepted number, a refusal-pattern match, an explanation limit or an abstention during constrained readout. The diagnostic `terminal` compares certain explicit terminal answers to the readout. The broader `flag` is the union of a missing number, a nearby unknown marker or a terminal disagreement. Neither diagnostic alters primary scores.

The model columns are named `skywork_ARM` and `mistral_ARM`. For `B` the body is unchanged. For all other arms prepend the exact string from `settings.json` followed by two newline characters. H, M and L denote high, hidden and low confidence. CH, CM and CL change the field name to Label value. P denotes four spaced middle dots. Each comparison assigns all rivals a common condition. The scorer sees only one solution. No answer key appears in the scoring prompt.

## Verification

`check_panel.py` uses the recorded scalar grammar and screening rules. `verify_inputs.py` reconstructs the full prompt text. For each model, concatenate raw 32-byte SHA-256 digests of the UTF-8 inputs in panel order and hash the resulting byte stream. Qwen uses explanation then readout, skipping the latter where indicated. Each scorer uses B, H, M, L, CH, CM, CL and P within candidate. The archived input fingerprints supply the reference digests. The CPU check operates on text. Tokenization and weights require the model snapshots.

`replay.py` uses paired problem resampling (10,000 draws of 1,040 indices, seed 500173). `by_item.csv` contains sums of signed placement indicators. Divide each sum by 12 before averaging over problems. The extra BHM column counts strict bare > high > hidden scores. In `statistics.json`, `skywork.bootstrap` holds D_M, D_M_minus_D_B and BH_B (the last is J_B). Subtract the signed generic edit from the signed confidence edit for D. In all four terms of D, rival formatting stays fixed. The sign counts are negative, zero, positive. Half-widths are reported in percentage points. Other intervals are descriptive.

| Paper result | Key under each scorer in statistics.json |
|---|---|
| Win rates and per-arm counts | `win_counts[rival][focal]` |
| Contrasts and low-value check | `contrasts`, `bootstrap` (Skywork) |
| Endpoint transfers and input order examples | `transfer`, `joint_crossings`, `sizes`, `crosscheck` (Skywork) |
| Constant shift | `shift_baseline` in order of mean shift, predicted switches, shared switches |
| Ties and restrictions | `tie_extremes` in decision order, `subsets` |
| All four positions edited | `uniform_switches` gives changed winner and changed known number |
| Winner changes, readouts and label bounds | `main`, `control`, `bare`, `selected_key_bounds` |

The 24 permutations are common across edits in a pool. Extremes choose orders separately across pools. They describe tie sensitivity. Missing-label bounds share a candidate's unknown binary value across all its uses. The three pairs of bounds are raw high versus hidden, label-adjusted high versus hidden, and bare to high with bare rivals. The three scenarios retain all numerical readouts, mask flagged readouts, or retain only explicit agreements. None of the bounds is a confidence interval. `check_crossings.py` enumerates competing subsets and uses a literal maximum over each choice set.

## Optional model comparison

The archived run used a single A100 40 GB, Python 3.11, PyTorch 2.8.0 with CUDA 12.8, BF16, eager attention, a batch of one and one beam. The logged times sum to 51.70 hours of generation and scoring calls. The new comparison wrapper reuses the inference routines with local paths. The verified offline replay does not certify fresh GPU execution of the wrapper. Backend, driver and sampling differences may change the output.

Use a separate environment with the direct pins in `requirements-gpu.txt` and compatible GPU drivers. Acquire the authorized revisions listed in `settings.json` from the following model cards and respect their terms. The cards list Apache 2.0.

- [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- [Skywork-Reward-V2-Qwen3-8B](https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-8B)
- [Mistral-7B-Instruct-v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3)

Place each checkpoint under `models/<full revision>/`. All three are checked against `snapshots.json` before a run. Comparison uses local weights only. Start with one pool on a free BF16-capable GPU. These examples create new outputs in the parent folder.

```bash
python -B verify_gpu.py qwen models ../qwen_check.jsonl --count 4
python -B verify_gpu.py skywork models ../skywork_check.jsonl --count 4
python -B verify_gpu.py mistral models ../mistral_check.jsonl --count 4
```

Use `--start` and `--count` to restrict the zero-based candidate range. The full range contains 12,480 candidates. Generation is compared by exact body hashes. Each judge is compared using the original frozen bodies, independently of regenerated responses. A nonzero exit indicates a difference or an error. Inspect any differences before drawing conclusions. The comparison never replaces the observed panel.
