# Unified Missing-Modality-Aware Fusion of Chest X-rays, Electrocardiograms, and Laboratory Tests for In-Hospital Mortality Prediction

Code and aggregate results for the paper. The study combines chest X-rays (CXR), electrocardiograms (ECG), and laboratory tests to predict in-hospital mortality when all or only some modalities are available.

## Repository structure

| Folder | Contents |
| --- | --- |
| `src/` | Data preparation, modality encoders, fusion models, training, evaluation, and statistical analyses. See the module guide below. |
| `scripts/` | `train_baseline.py` launches baseline training; `figures/` contains figure-generation scripts and shared plotting utilities. |
| `results/` | Saved aggregate metrics, seed summaries, confidence intervals, comparison tables, and figure inputs, grouped by experiment. Checkpoint entries are metadata, not model weights. |
| `configs/` | Input schemas (`inputs.json`), the recorded model environment (`environment.txt`), and SimMLM/CMF baseline configurations. |
| `assets/` | PDF components used to assemble the paper figures. |
| `tests/` | Tests for the CMF and SimMLM baseline implementations. |
| `vendor/` | Third-party CMF network and loss code with its license. Other model-specific dependencies are stored alongside their modules in `src/`. |
| `licenses/` | Third-party code and dataset license texts. Attribution is listed in `THIRD_PARTY.md`. |

The root also contains `reproduce.py` (public reproduction entry point), `requirements.txt` (analysis and plotting dependencies), and `LICENSE`.

### Source modules

Paths below are relative to `src/`.

| Folders | Purpose |
| --- | --- |
| `cohort/`, `cohort_rules/`, `symile/` | Cohort construction, eligibility checks, and Symile-MIMIC preprocessing. |
| `encoders/`, `fusion/` | CXR, ECG, and laboratory encoders; fusion models and their training/evaluation routines. |
| `baselines/`, `mlp/` | Comparison methods, including SimMLM, CMF-SMD, Flex-MoE, and MLP evaluation. |
| `ablation/`, `capacity/`, `matched_training/` | Component ablations, model-capacity comparisons, and matched-training analyses. |
| `observed/`, `weighted/` | Experiments with observed modality availability and weighted-model training/evaluation. |
| `missingness/`, `pressure/`, `mask_assignments/` | Missing-modality masks, stress experiments, and allocation summaries. |
| `calibration/`, `calibration_diagnostics/`, `calibration_resources/` | Risk calibration, calibration diagnostics, and related resource analyses. |
| `case_mix/`, `lab_availability/`, `modality_contrasts/`, `timing/` | Patient-group comparisons, laboratory availability, modality contrasts, and timing checks. |
| `analysis/`, `heatmap/`, `training/`, `training_curves/`, `training_history/` | Statistical summaries, figures, and training diagnostics/history. |

## Reproduce the public results

Use Python 3.12. From a fresh clone:

```bash
git clone https://github.com/yide0202/cxr-ecg-labs.git
cd cxr-ecg-labs
python -m pip install -r requirements.txt
python reproduce.py --output outputs
```

This recomputes aggregate summaries from the supplied tables, checks them against the saved results, and generates Figures 1a, 1b, 4, and 5. Tables are written to `outputs/tables/` and figures to `outputs/figures/`. Choose a new output directory for each run.

To check the aggregate statistics without generating figures:

```bash
python reproduce.py --output outputs_tables --no-figures
```

This command does not retrain models or recompute patient-level bootstrap confidence intervals. Calibration curves additionally require the external bin-level input:

```bash
python reproduce.py --output outputs_calibration --calibration-bins /path/to/risk_bins_15.csv
```

## Training and patient-level evaluation

Clinical records, individual predictions, prepared feature arrays, and trained checkpoints are not included. Full experiments require authorized MIMIC/Symile-MIMIC inputs, the prepared input layout, and model dependencies recorded in `configs/environment.txt`; `requirements.txt` covers only public analysis and plotting.

See `configs/inputs.json` for input schemas and the [baseline input guide](src/baselines/flexmoe/README.md) for the prepared asset layout. For example, to prepare and train SimMLM:

```bash
python src/baselines/prepare.py --method simmlm --assets FORMAL_ROOT --workdir SIMMLM_RUN
python scripts/train_baseline.py simmlm --workdir SIMMLM_RUN --seed 20260904
```

Replace `FORMAL_ROOT` with the existing feature directory containing `01_inventory/input_registry.json` and `03_processed/`; its parent must contain the registered encoder checkpoints. Set `SIMMLM_RUN` to a separate directory outside the repository and input tree. Training requires CUDA. Omit `--seed` to run all five fixed seeds. This example assumes those external assets are already prepared.

## License

Original code is covered by the [MIT license](LICENSE). Third-party components and clinical data retain their own terms; see [THIRD_PARTY.md](THIRD_PARTY.md) and `licenses/`.
