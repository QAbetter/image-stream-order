# When Better Coverage Tracking Admits More Errors

**A Fixed-Prediction Study of Image Stream Order**  
Jiapeng Wang · CVPR 2026 format · [ARIS](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep) coursework

Does tracking an admission quota more closely also reduce errors? We held predictions and block membership fixed and changed the order of image blocks. Longer segments brought coverage closer to its target while more incorrect predictions passed the gate.

| Fixed Scan policy, long minus short | Local coverage gap (percentage points) | Extra errors per 100 arrivals |
|---|---:|---:|
| MNIST and Fashion-MNIST, 14 vs. 1 block | −6.505 | +2.310 |
| ResNet-20, 18 vs. 1 block | −1.386 | +0.289 |
| MobileNetV2 ×0.5, 18 vs. 1 block | −2.366 | +0.435 |

These comparisons use synthetic orders. Both color models share their evaluation images. The intervals quantify variation across orders conditional on the fixed inputs and models. Switching policies on the same stream can give different results.

## Quick check

From the repository root, use Python 3.10 or newer. This read-only command requires only the standard library.

```sh
python check_results.py
```

It reads the archived stream records, checks the four simultaneous intervals in Table S2 using the saved critical value, and recomputes the three Table 3 effects above.

## Verify the paper from frozen scores

Use a fresh environment with Python 3.10. The commands below need no GPU, training or image downloads. The paper check generates its own working files under `build/`.

```sh
python -m pip install -r requirements-replay.txt
python experiments/verify.py
python experiments/verify_transfer.py
python scripts/check_paper.py
```

For full validation and test mask audits and an independent regeneration of the extension tables, run the following longer checks.

```sh
python tests/audit_release.py --split val
python tests/audit_release.py --split test
python scripts/replay_extensions.py
```

The extension runner compares the regenerated CSVs with the archive in a temporary directory. The [reproduction guide](experiments/README.md) covers CPU training, model inference, unit tests and the mapping from the paper's original paths to this repository.

## Repository map

| Directory | Contents |
|---|---|
| [src](src) and [configs](configs) | Classifiers, stream construction, admission policies, metrics and frozen settings |
| [scripts](scripts) | Training, controller evaluation, statistical analysis, figure generation and reproducibility checks |
| [experiments](experiments) | Ablations, transfer, intact-block replays and post hoc controls |
| [results](results) | Frozen scores, grayscale weights, per-stream records and summary tables |
| [tests](tests) | Regression tests, independent audits and expected paper rows |
| [refine-logs](refine-logs) and [research_logs](research_logs) | Original study plans and SHA-256 inputs used by the frozen runners |

## Results and interpretation

- [Table 1](results/analysis/main.csv) and [Table S2](results/analysis/comparisons.csv) summarize the grayscale experiment. Four planned comparisons use 24 order means with Bonferroni adjustment.
- [Order sensitivity](results/extended/reference.csv), [persistence](results/extended/mechanism_raw.csv) and [source transfer](results/extended/transfer_raw.csv) supply the paired analyses. The persistence endpoints use 12 paired orders. Tables S19–S23 are post hoc checks.
- [Per-view counts](results/analysis/view_reallocation.csv) trace which examples changed admission status. The offline matched quota uses the full stream and cannot establish online performance at equal throughput.

The [license](LICENSE) applies to project software. Original images and external RGB weights are obtained separately under their providers' terms. The [RGB fetch script](experiments/fetch_rgb.py) lists the public sources.
