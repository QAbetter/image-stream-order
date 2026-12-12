# Reproduction guide

Run commands from the repository root with assertions enabled. Use a fresh environment for each dependency set. The original project used [ARIS](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep) for the research workflow. The archived replay runs locally without an ARIS installation.

## From the paper to the code

| Paper reference or original location | Current location |
|---|---|
| Original classifiers and gates | [Vision pipeline](../src/vision_streams.py), [policies](../src/controllers.py), [schedules](../src/scenarios.py) |
| Original observations and summaries | [Per-stream data](../results/controller/test), [analysis](../results/analysis) |
| Study protocols | [Vision](../refine-logs/VISION_PLAN.md), [controllers](../refine-logs/EXPERIMENT_PLAN.md), [statistics](../research_logs/STATISTICAL_PLAN.md), [extensions](protocols) |
| Programs formerly in `review-stage/` | [experiments/](.) |
| CSV, JSON and NPZ files formerly in `review-stage/` | [results/extended/](../results/extended) |
| View breakdown originally in `reviews/` | [Per-view counts](../results/analysis/view_reallocation.csv), [independent implementation](../scripts/view_reallocation.py) |
| Figure 5 and S18, originally in `CVPR2026/scripts/` | [target_split.py](target_split.py) |
| S19–S23, originally in `CVPR2026/final_review/scripts/` | [S19](window_controls.py), [S20](paired_controls.py), [S21](quota_check.py), [S22](weak_check.py), [S23](policy_check.py) |
| Original table fragments in `expected/` | [Published row fixture](../tests/paper_rows.json) |

The frozen runner and its input manifests still use the original `refine-logs/` and `research_logs/` paths. Their hashes check file integrity. A local planning record cannot independently establish when a hypothesis was chosen.

## Archived replay and tests

Use Python 3.10 with `requirements-replay.txt`. The [quick check](../check_results.py) uses no third-party dependencies. The full paper check rebuilds the original and supplementary tables, case records, plots and order-level curve trace from archived data. It compares the rows and macros of 31 generated TeX files against the coursework paper. The fixture is used only for comparison. The case image panel requires the optional IDX download below.

```sh
python -m pip install -r requirements-replay.txt
python check_results.py
python scripts/check_paper.py
python tests/audit_release.py --split val
python tests/audit_release.py --split test
python scripts/replay_extensions.py
```

The validation and test audits independently reconstruct the original masks and statistics. The extension check regenerates the validation choices and all 18 CSVs from frozen scores. Its temporary output directory starts with only the two RGB caches. Stages run in this order:

1. `replay.py validation` chooses settings on the validation data.
2. `replay.py test` applies those settings and records the scale and source comparisons.
3. `severity.py` and `mechanism.py` generate the reduced mixtures and intact-block schedules.
4. `uncertainty.py` and `transfer.py` calculate paired intervals and transfer results.
5. `verify.py` and `verify_transfer.py` check consistency with the frozen implementation and archived primary results.

For a manual extension run, set `STREAM_REPLAY_DIR` to a scratch directory containing copies of `rgb.npz` and `mobile.npz`. Without that override, the individual generation programs write into `results/extended/`. The automated replay sets its own temporary directory. Use the paper check with the variable unset.

For all unit tests, including the small synthetic image tests, install CPU PyTorch in the replay environment.

```sh
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m unittest discover -s tests -v
```

## Original grayscale training and evaluation

The original CPU environment used Linux, Python 3.12.16, PyTorch 2.8.0 and one PyTorch thread. Use a separate Python 3.12 environment for the frozen CLI programs, which require `hashlib.file_digest`. The commands below download public image data and write fresh outputs under `replay/`. Use a new directory for each full run.

```sh
python -m pip install -r requirements.txt
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python scripts/build_scores.py --stage pilot --download --out replay
python scripts/build_scores.py --stage val --out replay
python scripts/build_scores.py --stage test --download --out replay
python scripts/audit_vision.py --cache data/idx --results replay
python scripts/run_controllers.py --split val --streams replay/pilot_streams --out replay/pilot_controller --seeds 0 --orders 2
python scripts/run_controllers.py --split val --streams replay/streams --out replay/controller
python scripts/run_controllers.py --split test --streams replay/streams --out replay/controller
python scripts/analyze.py --split val --results replay
python scripts/analyze.py --split test --results replay
python scripts/audit_decisions.py --split test --results replay
python scripts/whole_block_control.py --streams replay/streams --output replay/analysis/whole_block_control.csv
python scripts/summarize_whole_block.py --input replay/analysis/whole_block_control.csv
```

The optional `scripts/compare_vision.py --replay replay` and `scripts/compare_controllers.py --replay replay` checks compare regenerated artifacts with the archive. Timing measurements and numerical library versions can vary by machine. The pilot arrays are used by both comparators.

## Optional image checks and RGB inference

Use a working copy for these commands. The image archives and external checkpoints must come from their providers. The grayscale pixel audit requires the original IDX files. For the independent per-view CSV, run `python scripts/view_reallocation.py` and capture standard output as UTF-8. The counts should match `results/analysis/view_reallocation.csv`.

```sh
python experiments/fetch_idx.py
python tests/audit_release.py --split test --cache data/idx
python tests/audit_release.py --split val --cache data/idx
python scripts/paper_case_images.py --cache data/idx
```

The archived RGB environment was Python 3.9.25, CPU PyTorch 2.8.0, torchvision 0.23.0 and NumPy 2.0.2. The commands below regenerate RGB scores and overwrite the corresponding caches unless a separate `STREAM_REPLAY_DIR` is provided.

```sh
python experiments/fetch_rgb.py
python experiments/rgb.py
python experiments/rgb.py --mobile
```

The two networks share the same evaluation IDs and source orders. Online decisions use completed blocks. Whole-stream quota checks use future scores and serve only as offline comparisons. Error counts in the paper are reported per 100 arrivals. Rates in the raw CSVs are fractions.
