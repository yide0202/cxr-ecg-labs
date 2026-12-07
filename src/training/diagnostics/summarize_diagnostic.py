"""Summarize the fixed Topic1 diagnostic after every scheduled run completes.

Usage: python -B src/summarize_diagnostic.py
This script never imports the trainer, loads a checkpoint, or runs optimization.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from datetime import datetime, timezone

ROOT = Path(__import__('os').environ['TOPIC1_P109_ROOT']).resolve()
if Path(__file__).resolve().parent != ROOT / "src":
    raise RuntimeError("Run the script from the authorized diagnostic directory.")
sys.dont_write_bytecode = True
CACHE = ROOT / "runtime" / "summary_cache"
for name, relative in {
    "MPLCONFIGDIR": "matplotlib", "XDG_CACHE_HOME": "xdg",
    "TEMP": "temp", "TMP": "temp", "TMPDIR": "temp",
    "PYTHONPYCACHEPREFIX": "pycache",
}.items():
    directory = CACHE / relative
    directory.mkdir(parents=True, exist_ok=True)
    os.environ[name] = str(directory)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["MPLBACKEND"] = "Agg"

def resolved(path):
    return Path(str(Path(path).resolve()).removeprefix("\\\\?\\"))

def audit_guard(event, args):
    if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        path = resolved(os.fsdecode(args[0]))
        mode, flags = args[1], args[2] or 0
        writing = ((isinstance(mode, str) and any(c in mode for c in "wax+"))
                   or flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
        if writing and not path.is_relative_to(ROOT):
            raise PermissionError("Summary write escaped diagnostic directory: " + str(path))
        scientific_source = resolved(__import__('os').environ['TOPIC1_SOURCE_ROOT'])
        if not writing and path.is_relative_to(scientific_source) and not path.is_relative_to(scientific_source / ".venv"):
            raise PermissionError("Summary cannot read the scientific source project.")
    elif event in ("os.mkdir", "os.remove", "os.rmdir", "os.chmod", "os.utime"):
        if isinstance(args[0], (str, bytes, os.PathLike)) and not resolved(os.fsdecode(args[0])).is_relative_to(ROOT):
            raise PermissionError("Summary mutation escaped diagnostic directory.")
    elif event in ("os.rename", "os.link", "os.symlink"):
        for arg in args[:2]:
            if isinstance(arg, (str, bytes, os.PathLike)) and not resolved(os.fsdecode(arg)).is_relative_to(ROOT):
                raise PermissionError("Summary move or link escaped diagnostic directory.")

sys.addaudithook(audit_guard)
COMBINATIONS = ("001", "010", "100", "011", "101", "110", "111")
METRICS = ("AUPRC", "classification_BCE", "Brier")
LABELS = {"AUPRC": "AUPRC", "classification_BCE": "Classification BCE", "Brier": "Brier score"}
SPLITS = ("train", "validation")
GROUP_KEYS = ["model", "record_origin", "node", "split", "combination"]
ROW_KEYS = GROUP_KEYS + ["seed"]
KINDS = {
    "main_first_epoch": ("registered_main", "new_one_epoch_diagnostic"),
    "linear_probe": ("linear_probe", "new_fixed_probe"),
    "old_checkpoint_evaluation": ("registered_main", "old_checkpoint_new_train_validation_evaluation"),
}
FILES_READ = []
FIGURES = []

def local(path):
    path = resolved(ROOT / path)
    if not path.is_relative_to(ROOT):
        raise PermissionError("Artifact escaped diagnostic directory.")
    forbidden = {"test", "test_features", "final_test", "supplementary_validation_cxr_early_v1"}
    if any(part.lower() in forbidden for part in path.parts):
        raise PermissionError("Forbidden split or cohort path.")
    return path

def read_json(path):
    path = local(path)
    FILES_READ.append(path)
    return json.loads(path.read_text(encoding="utf-8-sig"))

def write_json(path, data):
    path = local(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

def write_csv(frame, filename):
    path = local("results/" + filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.17g")

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def check_ready():
    status = read_json("results/RUN_STATUS.json")
    require(status.get("status") == "COMPLETE", "All scheduled runs must be COMPLETE before summary; no partial summary is produced.")
    require(status.get("test_access") is False, "Completion record must explicitly confirm test_access=false.")
    plan = read_json("configs/diagnostic_plan.json")
    seeds = [int(x) for x in plan["seeds"]]
    require(len(seeds) == 5 and len(set(seeds)) == 5, "Exactly five distinct registered seeds required.")
    require(tuple(plan["evaluation"]["combinations"]) == COMBINATIONS, "Combination order differs from fixed plan.")
    require(plan["probe"]["max_epochs"] == 50 and plan["probe"]["minimum_epochs"] == 50, "Probe budget must remain fixed at 50 epochs.")
    expected = {}
    main_nodes_by_seed = {}
    for index, seed in enumerate(seeds, 1):
        label = f"seed{index:02d}"
        cfg = read_json(f"old_records/{label}/config.yaml")
        require(int(cfg["seed"]) == seed, f"Seed mapping mismatch for {label}.")
        main = read_json(f"runs/main_first_epoch/{label}/status.json")
        probe = read_json(f"runs/linear_probe/{label}/status.json")
        require(main.get("status") == "COMPLETE" and main.get("new_epochs") == 1, f"Main incomplete: {label}.")
        require(probe.get("status") == "COMPLETE" and probe.get("epochs") == 50 and probe.get("early_stopping") is False, f"Probe incomplete: {label}.")
        nodes = [int(x) for x in main["evaluation_nodes"]]
        require(len(nodes) == 9 and len(set(nodes)) == 9 and nodes == sorted(nodes) and nodes[0] == 0, f"Expected nine ordered first-epoch nodes: {label}.")
        require(nodes[:-1] == [0, 1, 5, 10, 25, 50, 100, 200] and nodes[-1] > 200, f"Unexpected fixed first-epoch schedule: {label}.")
        main_nodes_by_seed[seed] = nodes
        groups = {
            "main_first_epoch": [f"batch{x:03d}" for x in nodes],
            "linear_probe": [f"epoch{x:03d}" for x in range(51)],
            "old_checkpoint_evaluation": ["best", "last"],
        }
        for kind, names in groups.items():
            for node in names:
                path = local(f"runs/{kind}/{label}/evaluations/{node}/metrics.csv")
                require(path.is_file(), f"Missing completed evaluation: {path.relative_to(ROOT)}")
                expected[path] = (kind, seed, node)
    discovered = {local(path) for path in (ROOT / "runs").glob("**/evaluations/*/metrics.csv")}
    require(discovered == set(expected), "Evaluation inventory differs from the fixed 310-node schedule.")
    require(len(expected) == 310, "Expected 310 evaluation nodes across five seeds.")
    require(len({tuple(v) for v in main_nodes_by_seed.values()}) == 1, "First-epoch node positions differ across seeds.")
    return seeds, expected

def load_metrics(expected):
    frames = []
    for path, (kind, seed, node) in sorted(expected.items(), key=lambda item: str(item[0])):
        FILES_READ.append(path)
        frame = pd.read_csv(path, dtype={"combination": "string", "node": "string", "split": "string"})
        required = set(ROW_KEYS + ["n", "positive", *METRICS])
        require(required.issubset(frame.columns), f"Missing columns: {path}")
        require(len(frame) == 16, f"Expected 2 splits x (7 combinations + macro7): {path}")
        model, origin = KINDS[kind]
        require(frame["model"].eq(model).all() and frame["record_origin"].eq(origin).all(), f"Wrong model/origin: {path}")
        require(frame["seed"].eq(seed).all() and frame["node"].eq(node).all(), f"Wrong seed/node: {path}")
        require(set(frame["split"]) == set(SPLITS), f"Unexpected split: {path}")
        require(not frame.duplicated(ROW_KEYS).any(), f"Duplicate evaluation rows: {path}")
        require(np.isfinite(frame[list(METRICS)].to_numpy(dtype=float)).all(), f"Nonfinite metric: {path}")
        for split, subset in frame.groupby("split", sort=False):
            require(set(subset["combination"]) == set(COMBINATIONS) | {"macro7"}, f"Wrong combinations: {path}")
            require(subset["n"].nunique() == 1 and subset["positive"].nunique() == 1, f"Inconsistent cohort: {path}")
            require((subset["n"] > 0).all() and ((subset["positive"] >= 0) & (subset["positive"] <= subset["n"])).all(), f"Invalid counts: {path}")
            block = subset.set_index("combination")
            recomputed = block.loc[list(COMBINATIONS), list(METRICS)].mean(axis=0).to_numpy(dtype=float)
            supplied = block.loc["macro7", list(METRICS)].to_numpy(dtype=float)
            require(np.allclose(recomputed, supplied, rtol=0, atol=1e-12), f"macro7 is not an equal-weight metric mean: {path}")
        frame["source_metrics_file"] = path.relative_to(ROOT).as_posix()
        frame["prevalence"] = frame["positive"] / frame["n"]
        frames.append(frame)
    result = pd.concat(frames, ignore_index=True)
    require(not result.duplicated(ROW_KEYS).any(), "Duplicate metric identity across evaluation files.")
    for split, group in result.groupby("split"):
        require(group["n"].nunique() == 1 and group["positive"].nunique() == 1, f"Cohort counts changed between checkpoints or seeds: {split}")
    for _, group in result.groupby(GROUP_KEYS, dropna=False):
        require(group["seed"].nunique() == 5 and len(group) == 5, "An evaluation summary cell does not contain exactly five distinct seeds.")
    return result.sort_values(ROW_KEYS).reset_index(drop=True)

def summarize(frame, keys, values):
    rows = []
    for key, group in frame.groupby(keys, sort=True, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        require(group["seed"].nunique() == len(group), "More than one value per seed entered an aggregate.")
        require(group["seed"].nunique() == 5, "Five-seed summary requires exactly five seeds.")
        row = dict(zip(keys, key))
        row["n_seeds"] = 5
        for metric in values:
            array = group[metric].to_numpy(dtype=float)
            require(np.isfinite(array).all(), f"Invalid aggregate input: {metric}")
            row[metric + "_mean"] = float(array.mean())
            row[metric + "_sampleSD"] = float(array.std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)

def load_original_histories(seeds):
    validation, online = [], []
    source_name = {"AUPRC": "AUPRC", "classification_BCE": "loss", "Brier": "Brier"}
    for index, seed in enumerate(seeds, 1):
        history = read_json(f"old_records/seed{index:02d}/history.json")
        require(isinstance(history, list) and len(history) > 0, "Original history is empty.")
        epochs = [int(x["epoch"]) for x in history]
        require(epochs == list(range(1, len(history) + 1)), "Original history epoch coverage is not contiguous.")
        for record in history:
            epoch = int(record["epoch"])
            values = record["validation"]
            require(set(values) == set(COMBINATIONS), "Original validation history does not contain the seven combinations.")
            for code in COMBINATIONS:
                validation.append(dict(seed=seed, epoch=epoch, node=f"epoch{epoch:03d}",
                    model="registered_main", record_origin="original_training_history",
                    split="validation", combination=code,
                    **{name: float(values[code][field]) for name, field in source_name.items()}))
            mean = {name: float(np.mean([values[c][field] for c in COMBINATIONS])) for name, field in source_name.items()}
            for name, field in source_name.items():
                require(abs(mean[name] - record["selection"][field]) <= 1e-12, "Original selection differs from seven-combination mean.")
            validation.append(dict(seed=seed, epoch=epoch, node=f"epoch{epoch:03d}",
                model="registered_main", record_origin="original_training_history",
                split="validation", combination="macro7", **mean))
            online.append(dict(seed=seed, epoch=epoch, record_origin="original_training_history",
                quantity_type="online_stochastic_training_objective",
                online_train_BCE=float(record["train_bce"]),
                online_total_objective=float(record["train_loss"]),
                online_consistency_MSE=float(record["consistency"])))
    return pd.DataFrame(validation), pd.DataFrame(online)

def endpoint_comparison(metrics):
    main = metrics[metrics["record_origin"].eq(KINDS["main_first_epoch"][1])].copy()
    last_batches = main.groupby("seed")["completed_batches"].transform("max")
    endpoint = main.loc[main["completed_batches"].eq(last_batches)].copy()
    endpoint["checkpoint_stage"] = "new_first_epoch_end"
    old = metrics[metrics["record_origin"].eq(KINDS["old_checkpoint_evaluation"][1])].copy()
    old["checkpoint_stage"] = "old_" + old["node"].astype(str)
    selected = pd.concat([endpoint, old], ignore_index=True)
    wide = selected.pivot(index=["seed", "checkpoint_stage", "combination"], columns="split", values=list(METRICS))
    wide.columns = [f"{split}_{metric}" for metric, split in wide.columns]
    wide = wide.reset_index()
    metadata = selected.groupby(["seed", "checkpoint_stage", "combination"], as_index=False).agg(
        node=("node", "first"), record_origin=("record_origin", "first"),
        completed_batches=("completed_batches", "first"), original_epoch=("original_epoch", "first"))
    wide = metadata.merge(wide, on=["seed", "checkpoint_stage", "combination"], validate="one_to_one")
    wide["train_minus_validation_AUPRC"] = wide["train_AUPRC"] - wide["validation_AUPRC"]
    for metric in ("classification_BCE", "Brier"):
        wide["validation_minus_train_" + metric] = wide["validation_" + metric] - wide["train_" + metric]
    values = [f"{split}_{metric}" for metric in METRICS for split in SPLITS]
    values += ["train_minus_validation_AUPRC", "validation_minus_train_classification_BCE", "validation_minus_train_Brier"]
    summary = summarize(wide, ["checkpoint_stage", "combination"], values)
    return selected, wide, summary

def load_batch_losses(seeds, metrics):
    frames = []
    first = metrics[metrics["record_origin"].eq(KINDS["main_first_epoch"][1])]
    expected_rows = first.groupby("seed")["completed_batches"].max().to_dict()
    train_n = int(first.loc[first["split"].eq("train"), "n"].iloc[0])
    required = {"seed", "batch", "n", "partial_n", "classification_BCE",
                "consistency_MSE_partial", "lambda_cons", "total_objective", "gradient_norm_before_clip"}
    for index, seed in enumerate(seeds, 1):
        path = local(f"runs/main_first_epoch/seed{index:02d}/batch_losses.csv")
        FILES_READ.append(path)
        frame = pd.read_csv(path)
        require(required.issubset(frame.columns), f"Missing batch-loss fields: {path}")
        require(frame["seed"].eq(seed).all(), f"Wrong seed in batch-loss file: {path}")
        require(frame["batch"].tolist() == list(range(1, int(expected_rows[seed]) + 1)), f"Incomplete batch-loss history: {path}")
        require(int(frame["n"].sum()) == train_n and (frame["n"] > 0).all(), f"Batch rows do not cover the train cohort: {path}")
        require(((frame["partial_n"] >= 0) & (frame["partial_n"] <= frame["n"])).all(), f"Invalid partial-mask counts: {path}")
        numeric = ["classification_BCE", "consistency_MSE_partial", "lambda_cons", "total_objective", "gradient_norm_before_clip"]
        require(np.isfinite(frame[numeric].to_numpy(dtype=float)).all(), f"Nonfinite batch loss: {path}")
        reconstructed = frame["classification_BCE"] + frame["lambda_cons"] * frame["consistency_MSE_partial"]
        require(np.allclose(reconstructed, frame["total_objective"], atol=1e-6, rtol=1e-6), f"Batch objective decomposition mismatch: {path}")
        frame["record_origin"] = "new_one_epoch_diagnostic"
        frame["quantity_type"] = "online_stochastic_training_objective"
        frame["source_batch_losses_file"] = path.relative_to(ROOT).as_posix()
        frames.append(frame)
    return pd.concat(frames, ignore_index=True).sort_values(["seed", "batch"]).reset_index(drop=True)


def replay_summary(seeds):
    records = []
    flat = []
    components = ("total_objective", "classification_BCE", "consistency_MSE")
    for index, seed in enumerate(seeds, 1):
        record = read_json(f"runs/main_first_epoch/seed{index:02d}/replay_comparison.json")
        records.append(dict(seed=seed, **record))
        row = dict(seed=seed)
        for key, value in record.items():
            if isinstance(value, dict):
                row.update({f"{key}__{subkey}": subvalue for subkey, subvalue in value.items()})
            elif isinstance(value, list):
                require(len(value) == 3 and key.startswith("online_objective_"), "Unexpected replay vector.")
                row.update({f"{key}__{component}": subvalue for component, subvalue in zip(components, value)})
            else:
                row[key] = value
        flat.append(row)
    table = pd.DataFrame(flat)
    booleans = ("initialization_equal", "train_order_equal", "training_mask_counts_equal",
                "original_first_epoch_state_available", "epoch1_state_equal", "exact_first_epoch_replay_claim")
    aggregate = {"n_seeds": len(seeds), "boolean_counts": {}, "maximum_absolute_differences": {}}
    for key in booleans:
        values = [r.get(key) for r in records]
        aggregate["boolean_counts"][key] = {"true": sum(v is True for v in values),
                                          "false": sum(v is False for v in values),
                                          "unknown": sum(v is None for v in values)}
    for name in table:
        if name.startswith("online_objective_absdiff__") or name.startswith("validation_absdiff__"):
            aggregate["maximum_absolute_differences"][name] = float(table[name].max())
    return table, dict(per_seed=records, aggregate=aggregate)

def setup_style():
    matplotlib.rcParams.update({
        "font.family": "serif", "font.serif": ["DejaVu Serif"],
        "font.size": 10, "axes.labelsize": 10, "legend.fontsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": 300, "text.usetex": False,
    })

COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#777777")

def save_figure(fig, name, caption):
    figure_dir = local("figures")
    figure_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        path = figure_dir / f"{name}.{suffix}"
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.12)
        require(path.stat().st_size > 0, "Empty figure output.")
    plt.close(fig)
    FIGURES.append(dict(name=name, png=f"figures/{name}.png", pdf=f"figures/{name}.pdf", caption=caption))

def axis_style(ax, kind, xs, split):
    if kind == "main":
        ax.set_xscale("symlog", linthresh=1, base=10)
        ax.set_xlim(0, max(xs))
        ticks = sorted(set(int(x) for x in xs))
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(x) for x in ticks], rotation=30)
        ax.set_xlabel(f"Completed first-epoch batches ({split})")
    else:
        ax.set_xlabel(f"Completed probe epochs ({split})")
        ax.set_xlim(0, 50)
        ax.set_xticks([0, 10, 20, 30, 40, 50])
    ax.grid(axis="y", alpha=0.18, linewidth=0.6)

def per_seed_curves(frame, seed, kind):
    data = frame[frame["seed"].eq(seed)].copy()
    xname = "completed_batches" if kind == "main" else "epoch"
    fig, axes = plt.subplots(3, 2, figsize=(11.6, 9.0), sharex="col")
    for j, split in enumerate(SPLITS):
        part = data[data["split"].eq(split)]
        for i, metric in enumerate(METRICS):
            ax = axes[i, j]
            for k, code in enumerate((*COMBINATIONS, "macro7")):
                subset = part[part["combination"].eq(code)].sort_values(xname)
                ax.plot(subset[xname], subset[metric], label=code,
                        color="black" if code == "macro7" else COLORS[k],
                        linewidth=2.1 if code == "macro7" else 1.0,
                        alpha=1.0 if code == "macro7" else 0.75,
                        linestyle="-" if code == "macro7" or k % 2 == 0 else "--",
                        marker="o" if kind == "main" and code == "macro7" else None, markersize=3)
            ax.set_ylabel(LABELS[metric])
            axis_style(ax, kind, part[xname], split)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=8, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    name = f"{'main_first_epoch' if kind == 'main' else 'linear_probe'}_seed{seed}"
    save_figure(fig, name,
        f"Seed {seed}; {'registered main model, nine first-epoch nodes' if kind == 'main' else 'fixed linear probe, epochs 0 through 50'}. "
        "Each line is one separately evaluated modality combination; macro7 is the equal-weight arithmetic mean of the seven metrics. "
        "Columns show train and validation; rows show AUPRC, classification BCE, and Brier. "
        + ("The batch axis uses a symmetric log scale with a linear region from 0 to 1." if kind == "main" else "Epoch 0 is the untrained initialization."))

def mean_curve(ax, data, xname, metric, split, color):
    part = data[data["split"].eq(split) & data["combination"].eq("macro7")]
    values = part.pivot(index=xname, columns="seed", values=metric).sort_index()
    require(values.shape[1] == 5 and values.notna().all().all(), "Incomplete five-seed curve.")
    xs = values.index.to_numpy(dtype=float)
    means = values.mean(axis=1).to_numpy()
    sd = values.std(axis=1, ddof=1).to_numpy()
    ax.plot(xs, means, color=color, label=f"{split}: 5-seed mean")
    ax.fill_between(xs, means - sd, means + sd, color=color, alpha=0.18, linewidth=0)
    return xs

def aggregate_curves(frame, kind):
    xname = "completed_batches" if kind == "main" else "epoch"
    fig, axes = plt.subplots(3, 2, figsize=(10.6, 8.5), sharex="col")
    for j, split in enumerate(SPLITS):
        for i, metric in enumerate(METRICS):
            ax = axes[i, j]
            xs = mean_curve(ax, frame, xname, metric, split, COLORS[j])
            ax.set_ylabel(LABELS[metric])
            axis_style(ax, kind, xs, split)
    handles = [axes[0, j].get_legend_handles_labels()[0][0] for j in range(2)]
    fig.legend(handles, [f"{s}: mean +/- sample SD" for s in SPLITS], loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save_figure(fig, f"{'main_first_epoch' if kind == 'main' else 'linear_probe'}_five_seed",
        f"{'Nine first-epoch evaluation nodes of the registered main model' if kind == 'main' else 'Fixed linear probe epochs 0 through 50'}. "
        "Each seed first contributes its equal-weight macro7 metric. Lines are means across five distinct seeds; "
        "shading is one sample standard deviation (ddof=1), not a confidence interval. Train and validation are separate columns.")

def combined_overview(main, probe):
    fig, axes = plt.subplots(3, 2, figsize=(11.6, 8.6), sharex="col")
    for j, (frame, kind, xname) in enumerate(((main, "main", "completed_batches"), (probe, "probe", "epoch"))):
        for i, metric in enumerate(METRICS):
            ax = axes[i, j]
            for k, split in enumerate(SPLITS):
                xs = mean_curve(ax, frame, xname, metric, split, COLORS[k])
            ax.set_ylabel(LABELS[metric])
            axis_style(ax, kind, xs, "main model" if kind == "main" else "linear probe")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save_figure(fig, "diagnostic_overview",
        "Left: registered main model over one epoch; right: fixed linear probe over 50 epochs. "
        "These are different models and training budgets, shown on separate batch and epoch axes. "
        "All curves use macro7 within each seed, followed by a five-seed mean; shading is sample SD (ddof=1), not a confidence interval. "
        "Blue denotes train and orange denotes validation; classification BCE excludes the consistency objective.")

def original_history_figures(validation, online, seeds):
    for seed in seeds:
        data = validation[validation["seed"].eq(seed)]
        train = online[online["seed"].eq(seed)].sort_values("epoch")
        fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.5))
        for i, metric in enumerate(METRICS):
            ax = axes.flat[i]
            for k, code in enumerate((*COMBINATIONS, "macro7")):
                part = data[data["combination"].eq(code)].sort_values("epoch")
                ax.plot(part["epoch"], part[metric], color="black" if code == "macro7" else COLORS[k],
                        linewidth=2 if code == "macro7" else 1, label=code,
                        linestyle="-" if code == "macro7" or k % 2 == 0 else "--")
            ax.set_xlabel("Original training epoch (validation)")
            ax.set_ylabel(LABELS[metric])
            ax.grid(axis="y", alpha=0.18)
        ax = axes.flat[3]
        ax.plot(train["epoch"], train["online_train_BCE"], color=COLORS[0])
        ax.set_xlabel("Original training epoch (online train)")
        ax.set_ylabel("Online training BCE")
        ax.grid(axis="y", alpha=0.18)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=8, frameon=False)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        save_figure(fig, f"original_history_seed{seed}",
            f"Seed {seed}, original recorded history only. The first three panels show original validation metrics by combination and macro7. "
            "The fourth panel separately shows online train_bce, averaged across stochastic mask assignments and changing model states within each epoch. "
            "That online quantity is not a fixed-checkpoint train evaluation and must not be subtracted from validation BCE as a generalization gap.")

def batch_loss_figures(batches, seeds):
    fields = ("classification_BCE", "consistency_MSE_partial", "total_objective")
    ylabels = ("Online classification BCE", "Partial-mask consistency MSE", "Online total objective")
    for seed in seeds:
        data = batches[batches["seed"].eq(seed)].sort_values("batch")
        fig, axes = plt.subplots(3, 1, figsize=(10.5, 8.5), sharex=True)
        for ax, field, ylabel in zip(axes, fields, ylabels):
            ax.plot(data["batch"], data[field], color=COLORS[0], alpha=0.5, linewidth=0.75, label="Raw batch value")
            rolling = data[field].rolling(window=20, min_periods=1).mean()
            ax.plot(data["batch"], rolling, color=COLORS[1], linewidth=1.6, label="Trailing 20-batch mean")
            ax.set_ylabel(ylabel)
            ax.grid(axis="y", alpha=0.18)
        axes[-1].set_xlabel("Completed batches in the new first epoch")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        save_figure(fig, f"main_batch_losses_seed{seed}",
            f"Seed {seed}; online first-epoch batch losses. Separate panels show classification BCE, "
            "consistency MSE on partial-modality rows, and total objective (BCE + lambda times consistency MSE). "
            "Thin lines show raw values. Thick lines show an unweighted trailing mean over up to 20 recorded batches "
            "(window=20, min_periods=1; shorter windows at the beginning). "
            "These stochastic online quantities are not compared directly with fixed-checkpoint evaluation BCE.")


def hash_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true", help="Check completed inputs and statistical identities without writing tables or figures.")
    args = parser.parse_args()
    seeds, inventory = check_ready()
    global np, pd, matplotlib, plt
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    data = load_metrics(inventory)
    seed_summary = summarize(data, GROUP_KEYS, list(METRICS))
    old_validation, old_online = load_original_histories(seeds)
    endpoints_long, endpoints, endpoint_summary = endpoint_comparison(data)
    replay_table, replay = replay_summary(seeds)
    batches = load_batch_losses(seeds, data)
    if args.validate_only:
        print(json.dumps({"status": "VALIDATED", "evaluation_files": len(inventory), "metric_rows": len(data),
                          "seeds": seeds, "writes": "runtime caches only"}, ensure_ascii=False))
        return
    write_csv(data, "all_diagnostic_metrics.csv")
    write_csv(seed_summary, "diagnostic_metrics_five_seed_summary.csv")
    write_csv(old_validation, "original_history_validation_metrics.csv")
    write_csv(old_online, "original_history_online_training_loss.csv")
    write_csv(endpoints_long, "old_best_last_and_first_epoch_end_metrics.csv")
    write_csv(endpoints, "old_best_last_and_first_epoch_end_train_validation.csv")
    write_csv(endpoint_summary, "old_best_last_and_first_epoch_end_five_seed_summary.csv")
    write_csv(replay_table, "replay_comparison_summary.csv")
    write_csv(batches, "main_batch_losses.csv")
    write_json("results/replay_comparison_summary.json", replay)
    setup_style()
    first = data[data["record_origin"].eq(KINDS["main_first_epoch"][1])]
    probe = data[data["record_origin"].eq(KINDS["linear_probe"][1])]
    for seed in seeds:
        per_seed_curves(first, seed, "main")
        per_seed_curves(probe, seed, "probe")
    aggregate_curves(first, "main")
    aggregate_curves(probe, "probe")
    combined_overview(first, probe)
    original_history_figures(old_validation, old_online, seeds)
    batch_loss_figures(batches, seeds)
    write_json("figures/figure_captions.json", FIGURES)
    inputs = [{"path": path.relative_to(ROOT).as_posix(), "sha256": hash_file(path)} for path in sorted(set(FILES_READ))]
    write_json("results/diagnostic_summary_manifest.json", {
        "status": "COMPLETE", "created_utc": datetime.now(timezone.utc).isoformat(),
        "script_sha256": hash_file(Path(__file__)), "evaluation_files": len(inventory),
        "metric_rows": len(data), "seeds": seeds, "figure_pairs": len(FIGURES),
        "statistical_unit": "seed", "seed_aggregation": "mean and sample SD (ddof=1), n=5",
        "within_seed_aggregation": "seven separately calculated combination metrics; unweighted arithmetic mean",
        "confidence_intervals_computed": False, "original_history_train_quantity": "online stochastic BCE, separate panel",
        "evaluated_splits": list(SPLITS), "training_executed": False, "scientific_source_project_read": False,
        "inputs": inputs, "figures": FIGURES,
    })
    print(json.dumps({"status": "COMPLETE", "metric_rows": len(data), "figure_pairs": len(FIGURES),
                      "summary": str(ROOT / "results/diagnostic_summary_manifest.json")}, ensure_ascii=False))

if __name__ == "__main__":
    main()



