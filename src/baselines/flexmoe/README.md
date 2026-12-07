# Flex-MoE (adapted)

This is the implementation used for the manuscript's Flex-MoE comparison. It retains the author model, missing-modality bank, specialized routing, gate loss, and five-epoch availability curriculum. The interface uses three frozen feature vectors and binary mortality labels. The supplied FastMoE single-device reference executor uses the authors' `BruteForceMoELinear`; no CUDA-extension equivalence is claimed.

## Inputs

Use the baseline assets already prepared from authorized study data. No clinical records, features, masks, predictions, or fitted weights are distributed in this directory.

```text
assets/
  inputs/cohort/{train,validation}.parquet
  inputs/features/seed01/{cxr,ecg,labs}/{train,validation}.npy
  inputs/features/seed01/{cxr,ecg,labs}/manifest.json
  ... seed02 to seed05
  inputs/training_masks/seed01_epoch001.npy
  ... five seeds, epochs 001 to 050
  audit/development_input_checks.json
  audit/training_masks_and_orders.json
```

The cohort fields used by this trainer are `split`, `subject_id`, `hadm_id`, `sample_id_hash`, and binary `hospital_expire_flag`. Feature arrays must be finite `float32`, in the exact cohort row order, with CXR/ECG/Labs widths 2048/320/128. The corresponding manifests record encoder seed, source checkpoint identity, split arrays, and cohort identity. The cohort check records include row and positive counts for both splits and zero patient overlap. The mask registry holds `seed`, `epoch`, relative `path`, file and array identities, `order_sha256`, seven-combination `counts`, and `matched_existing_file`. Each mask array is nonempty Boolean `[train_rows, 3]` in CXR/ECG/Labs order. These saved masks and shuffled orders are reused; the preparation command does not generate replacement masks or source encoders.

For the paper's inputs, the training and validation sets contain 5,416 and 418 admissions. The five seeds are 20260904–20260908. Missing-modality masks remain bound to their original rows when the first five epochs are stably sorted by descending available-modality count; epochs 6 onward use the original shuffling rule.

## Run

From this directory, with the model dependencies installed:

```bash
python prepare.py --workdir /path/to/flex_run --assets /path/to/baseline_assets
```

Set `TOPIC1_BASELINE_ROOT=/path/to/flex_run` and `TOPIC1_BASELINE_ASSETS=/path/to/baseline_assets` in the environment, then:

```bash
python train.py --seed 20260904
```

Omit `--seed` to execute the five fixed fits. Training requires CUDA. Source and input integrity records are generated in the external work directory; neither the input assets nor the source tree are overwritten. The existing optimizer, scheduler, loss, early stopping, and validation selection rules are unchanged. The run saves the best and last checkpoints, validation metrics and predictions, and training history under `runs/flex_moe/`.

## Upstream code

The selected author files are retained unchanged from [Flex-MoE](https://github.com/UNITES-Lab/Flex-MoE) and [FastMoE](https://github.com/laekov/fastmoe). FastMoE's Apache-2.0 license is included. Flex-MoE declares MIT in its original README, which is preserved; the source snapshot and upstream repository do not provide a standalone license file.
