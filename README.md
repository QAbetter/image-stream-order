# When Better Coverage Tracking Admits More Errors

**A Fixed-Prediction Study of Image Stream Order**  
Jiapeng Wang · English coursework paper · CVPR 2026 format

This repository contains the experimental code and archived results for a study of selective image classification. It was developed with [ARIS](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep). Each replay holds predictions fixed and changes the order in which images reach an admission gate. On the tested schedules, longer segments reduce the local coverage gap while increasing the number of wrong admissions. The schedules are synthetic. The two color models share their evaluation images.

## Check the main results

With Python 3.10 or later, run the following command from this directory. It uses the standard library and archived CSV files. No network access, training, GPU or package installation is required.

```sh
python check_results.py
```

This command recomputes the four paired Table S2 intervals using the archived critical value and checks the Table 3 changes in wrong admissions. Expected changes per 100 arrivals are +2.310 on grayscale, +0.289 on ResNet-20 and +0.435 on MobileNetV2.

## Where to find the evidence

| Paper component | Files |
|---|---|
| Policies, scheduling and metrics | [src](src), [configs](configs) |
| Training and inference | [build_scores.py](scripts/build_scores.py), [vision_streams.py](src/vision_streams.py), [rgb.py](review-stage/rgb.py) |
| Original protocol | [Study plan](research_logs/STATISTICAL_PLAN.md), [controller runner](scripts/run_controllers.py), [analysis](scripts/analyze.py) |
| Original results | [Per-stream records](results/controller/test), [aggregates](results/analysis), [score caches](results/streams) |
| Order, severity, persistence and transfer | [Replay programs and records](review-stage) |
| Figure 5 and Table S18 | [Target-specific analysis](CVPR2026/scripts/target_split.py) |
| Tables S19–S23 | [Additional controls](CVPR2026/final_review/scripts) |
| Reference table values and macros | [Expected LaTeX fragments](expected) |

## Replay from archived scores

The analysis environment used Python 3.10.11 on Windows. The following checks read the saved outputs.

```sh
python -m pip install -r requirements-replay.txt
python -B review-stage/verify.py
python -B review-stage/verify_transfer.py
```

To rebuild the target analysis and the post hoc controls, use a working copy. These commands write to the CVPR2026 subdirectories. Compare generated TeX rows with the matching files in expected/.

```sh
python CVPR2026/scripts/target_split.py
python CVPR2026/final_review/scripts/window_controls.py
python CVPR2026/final_review/scripts/paired_controls.py
python CVPR2026/final_review/scripts/quota_check.py
python CVPR2026/final_review/scripts/weak_check.py
python CVPR2026/final_review/scripts/policy_check.py
```

For a complete extension replay run these commands first in a disposable copy. They regenerate the recorded CSV files.

```sh
python review-stage/replay.py validation
python review-stage/replay.py test
python review-stage/severity.py
python review-stage/mechanism.py
python review-stage/uncertainty.py
python review-stage/transfer.py
python scripts/paper_extension.py
```

## Original experiments

The original grayscale environment used Linux, Python 3.12.16, the dependencies in requirements.txt and CPU PyTorch 2.8.0. Run the following from the repository root in a separate environment. The build uses a new replay/ directory and downloads the original public datasets.

```sh
python -m pip install -r requirements.txt
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m unittest discover -s tests -v
python scripts/build_scores.py --stage pilot --download --out replay
python scripts/build_scores.py --stage val --out replay
python scripts/build_scores.py --stage test --download --out replay
python scripts/run_controllers.py --split val --streams replay/streams --out replay/controller
python scripts/run_controllers.py --split test --streams replay/streams --out replay/controller
python scripts/analyze.py --split val --results replay
python scripts/analyze.py --split test --results replay
python scripts/audit_decisions.py --split test --results replay
python scripts/whole_block_control.py --streams replay/streams --output replay/analysis/whole_block_control.csv
python scripts/summarize_whole_block.py --input replay/analysis/whole_block_control.csv
```

For optional RGB inference, see the [reproduction notes](review-stage/REPRODUCE.md). The archived RGB runs used Python 3.9.25, CPU PyTorch 2.8.0, torchvision 0.23.0 and NumPy 2.0.2. Obtain original image collections and RGB model weights from their providers. The repository includes model outputs, IDs and labels used in the analyses. The [project license](LICENSE) covers project code. Third-party datasets and checkpoints retain their own terms.

## Interpretation

The four primary comparisons use 24 order means and Bonferroni adjustment. The exploratory persistence intervals describe 12 paired orders conditional on the images and classifiers. An offline quota ranks the full stream and cannot establish online performance at matched throughput. The discussion section of the paper covers the limits of the design.
