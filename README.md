# Attention Gating and LoRA for High-Resolution Land-Cover Segmentation

Reproduction materials for *Attention Gating and LoRA for High-Resolution Land-Cover Segmentation: Baseline Learning-Rate Sensitivity and Held-Out Evaluation on LoveDA*. The study compares DINOv2 ViT-S/14 fine-tuning and LoRA with post-attention gating, using 15 Epoch-50 checkpoints and 1,669 LoveDA official validation tiles.

## Install

Use Python 3.11 or 3.12. Install [PyTorch](https://pytorch.org/get-started/locally/) for your device, then install the remaining dependencies from the repository root.

```bash
python -m pip install -r requirements.txt
```

The archived results used PyTorch 2.11.0+cu128, Transformers 4.57.6, NumPy 2.5.5, SciPy 1.17.1, scikit-image 0.26.0, and Matplotlib 3.10.9 on Windows. Table and aggregate figure generation runs on CPU. Exact qualitative re-inference was tested on an NVIDIA RTX 4070 Laptop GPU (8 GB) with bfloat16. The default DINOv2 backbone uses the [archived upstream revision](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056).

## Release files

Download the ZIPs you need from [Releases](https://github.com/111222kmkmkm/loveda-gating-reproducibility/releases), verify them against `SHA256SUMS.txt`, then extract them directly into the repository root. Each archive contains the paths expected by the commands below.

| Archive | Contents |
| --- | --- |
| `summary_archive_v1.zip` | LoveDA split and evaluation manifests. Per-tile confusion matrices and boundary counts, training curves and configuration audits, probe summaries and logs, qualitative tile selection statistics, and reference outputs for Tables 1–3, Tables S1–S5, and Figs. 1–4. |
| `checkpoints_seed42_v1.zip` | Nine Epoch-50 checkpoints, including the five used by the qualitative figures. |
| `checkpoints_seed1024_v1.zip` | Six Epoch-50 checkpoints. |
| `auxiliary_weights_v1.zip` | Earlier pilot and best-epoch weights plus gate means and projection bases. |

Use `sha256sum -c SHA256SUMS.txt` with all four ZIPs, or compare individual downloads with PowerShell's `Get-FileHash -Algorithm SHA256`.

Archive paths were rewritten relative to the repository or dataset root. The archived tile assignments, numerical results and model weights were preserved. The raw LoveDA imagery and masks come from the [official dataset release](https://doi.org/10.5281/zenodo.5706578). The dataset has its own [license and terms](https://github.com/Junjue-Wang/LoveDA#license).

## Reproduce Tables 1–3 and S1–S5, and Figs. 1–4

Input comes from the summary archive. Use a separate output directory so the archived reference values remain available for comparison. The supplementary table builder also reads the archived four-tile selection and counts. Run from the repository root.

```bash
python attn_rs_lab/scripts/build_fig1_overview.py --out-dir reproduced
python attn_rs_lab/scripts/build_paper_package_v1.py --project-root . --out-dir reproduced
python -c "import shutil; shutil.copyfile('paper_artifacts_v1/fig6_selected_tiles.json', 'reproduced/fig6_selected_tiles.json')"
python attn_rs_lab/scripts/build_supplementary_tables.py --project-root . --out-dir reproduced
```

The outputs are Markdown and LaTeX tables, PNG and PDF figures, and a `verified_numbers.json` file. The aggregate pipeline retains the 2,000 bootstrap resamples and documented seed schedules. Compare the output against the reference tables and JSON in `paper_artifacts_v1/`.

## Reproduce Figs. 5 and S1

Extract official `Val.zip` so the `--data-root` directory contains `Val/Urban` and `Val/Rural`. Use the summary archive and seed-42 checkpoint archive. The script selects four tiles from the frozen statistics and verifies the 20 checkpoint–tile pairs against the archived confusion matrices and boundary counts before plotting.

```bash
python attn_rs_lab/scripts/build_fig6_qualitative.py --project-root . --data-root /path/to/LoveDA --out-dir reproduced
```

## Checkpoints, training, and official validation

See [all 15 training commands](TRAINING.md) for model presets and exact configuration flags. For full replication, extract both official `Train.zip` and `Val.zip` under `data/LoveDA`, or set `--data-root` to the directory containing both splits. `check_data.py` audits the dataset and the archived split. It reports 2,144 training tiles, 378 internal validation tiles, and 1,669 official validation tiles.

```bash
python attn_rs_lab/scripts/check_data.py
python attn_rs_lab/scripts/eval_official_val_blind.py --manifest splits/official_val_locked_manifest_v1.json --out-dir reproduced_official_val --confirm-final-lock-unlock-official-val
```

With both checkpoint archives extracted, the last command re-evaluates the archived weights and writes per-tile statistics and a comparison summary to a fresh directory. It requires the LoveDA dataset and a GPU. To evaluate fresh training instead, copy the manifest and point its `run_dir` entries at the new outputs.

The two internal probes use `diagnose_c_vs_d_gate_reliance.py` and `diagnose_gate_6dof_ladder.py` in `attn_rs_lab/scripts/`. Each supports `--help` and accepts dataset, split, run, and output locations. The diagnostic summaries report gate intervention sensitivity and the 6-dimensional projection ladder.

## Numerical and smoke tests

Run the synthetic tests from the repository root.

```bash
python attn_rs_lab/tests/test_eval_official_val_blind.py
python attn_rs_lab/tests/test_metrics_and_mask.py
```

The integration checks exercise the training and diagnostic command-line entry points. Extract the summary archive and the seed-42 checkpoint archive, then place both LoveDA official splits under `data/LoveDA`. These checks use the saved split and run layout and initialize the pinned DINOv2 model as needed.

```bash
python attn_rs_lab/tests/test_c_vs_d_gate_reliance.py
python attn_rs_lab/tests/test_d_mode_gate.py
python attn_rs_lab/tests/test_gate_6dof_ladder.py
```

## Licenses

Source code and documentation are released under the [MIT License](LICENSE). The released checkpoints incorporate DINOv2 components. See the [upstream Apache 2.0 terms](DINOv2-LICENSE.txt) included with the weights. LoveDA retains the terms of its official dataset release.
