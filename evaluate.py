import csv
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from src.data import build_windows, make_partition, read_config, read_json, transform, write_json
from src.figures import draw_pipeline, draw_trace
from src.models import clipped_predictions, configure_cpu, make_mlp, predict_mlp


def write_table(path, fields, columns):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(zip(*columns))


def predict_all(config, test, run, checkpoints):
    chronological = transform(test.histories, run["scaler"])
    sorted_histories = transform(test.histories, run["scaler"], sorted_input=True)
    with np.load(checkpoints / "ridge.npz") as ridge:
        raw_ridge = chronological @ ridge["coefficients"] + ridge["intercept"]
    predictions = {"ridge": clipped_predictions(raw_ridge)}
    settings = config["mlp"]
    for variant, features in (("chronological", chronological), ("sorted", sorted_histories)):
        for seed in settings["seeds"]:
            name = f"{variant}_{seed}"
            model = make_mlp(features.shape[1], settings["hidden_widths"])
            checkpoint = torch.load(checkpoints / f"{name}.pt", map_location="cpu", weights_only=True)
            model.load_state_dict(checkpoint)
            predictions[name] = clipped_predictions(predict_mlp(model, features))
    return predictions


def score(predictions, test, config, session_ids, results_dir):
    seeds = config["mlp"]["seeds"]
    errors = {name: np.abs(test.targets - prediction) for name, prediction in predictions.items()}
    session_mae = {name: error.reshape(len(session_ids), -1).mean(axis=1)
                   for name, error in errors.items()}
    summaries = {}
    variant_sessions = {}
    for variant in ("chronological", "sorted"):
        seed_sessions = np.stack([session_mae[f"{variant}_{seed}"] for seed in seeds])
        seed_mae = seed_sessions.mean(axis=1)
        summaries[variant] = {
            "seed_mae_pp": dict(zip(map(str, seeds), seed_mae.tolist())),
            "mean_mae_pp": float(seed_mae.mean()),
            "sample_standard_deviation_pp": float(seed_mae.std(ddof=1)),
        }
        variant_sessions[variant] = seed_sessions.mean(axis=0)
    differences = session_mae["ridge"] - variant_sessions["chronological"]
    settings = config["evaluation"]
    rng = np.random.default_rng(settings["bootstrap_seed"])
    draws = rng.choice(differences, size=(settings["bootstrap_replicates"], len(differences)))
    tail = (1.0 - settings["confidence_level"]) / 2.0
    lower, upper = np.quantile(draws.mean(axis=1), [tail, 1.0 - tail])
    grouped = {}
    for label, selected in (("stable", ~test.transitions), ("transition", test.transitions)):
        group_mae = {name: float(error[selected].mean()) for name, error in errors.items()}
        grouped[label] = {
            "targets": int(selected.sum()),
            "ridge_mae_pp": group_mae["ridge"],
            **{
                variant: {
                    "seed_mae_pp": {str(seed): group_mae[f"{variant}_{seed}"] for seed in seeds},
                    "mean_mae_pp": float(np.mean([group_mae[f"{variant}_{seed}"] for seed in seeds])),
                }
                for variant in ("chronological", "sorted")
            },
        }
    table = {
        "session_id": session_ids,
        **{f"{name}_mae_pp": values for name, values in session_mae.items()},
        **{f"{variant}_mean_mae_pp": values for variant, values in variant_sessions.items()},
        "ridge_minus_chronological_pp": differences,
    }
    write_table(results_dir / "session_errors.csv", table.keys(), table.values())
    return {
        "test_sessions": len(session_ids),
        "test_targets": len(test.targets),
        "ridge_mae_pp": float(session_mae["ridge"].mean()),
        **summaries,
        "primary_comparison": {
            "ridge_minus_chronological_pp": float(differences.mean()),
            "confidence_level": settings["confidence_level"],
            "lower_pp": float(lower),
            "upper_pp": float(upper),
            "hypothesis_supported": bool(lower > 0.0),
        },
        "ablation_sorted_minus_chronological_pp": float(
            (variant_sessions["sorted"] - variant_sessions["chronological"]).mean()
        ),
        "transition_diagnostic": grouped,
    }


def save_trace(config, predictions, test, results_dir, figures_dir):
    first = np.flatnonzero(test.transitions)[0]
    session_id = test.session_ids[first]
    block = test.target_blocks[first]
    settings = config["evaluation"]
    in_range = (
        (test.session_ids == session_id)
        & (test.target_blocks >= block - settings["trace_preceding_blocks"])
        & (test.target_blocks <= block + settings["trace_following_blocks"])
    )
    blocks = test.target_blocks[in_range]
    observed = test.targets[in_range]
    ridge = predictions["ridge"][in_range]
    seed = config["mlp"]["search_seed"]
    chronological = predictions[f"chronological_{seed}"][in_range]
    table = {
        "session_id": test.session_ids[in_range],
        "target_block": blocks,
        "observed_qber_percent": observed,
        "ridge_qber_percent": ridge,
        f"chronological_{seed}_qber_percent": chronological,
        "transition": test.transitions[in_range],
    }
    write_table(results_dir / "trace.csv", table.keys(), table.values())
    draw_trace(figures_dir / "forecast_trace.pdf", blocks, observed, ridge, chronological, block, seed)
    return {
        "session_id": int(session_id),
        "chronological_seed": seed,
        "transition_block": int(block),
        "first_target_block": int(blocks[0]),
        "last_target_block": int(blocks[-1]),
    }


def evaluate(config, results_dir, figures_dir):
    started = perf_counter()
    run = read_json(results_dir / "run.json")
    partition = read_json(results_dir / "partition.json")
    if run["config"] != config or partition != make_partition(config):
        raise ValueError("The configuration or session partition does not match the saved run.")
    session_ids = partition["test"]
    test = build_windows(config["simulation"], session_ids)
    predictions = predict_all(config, test, run, results_dir / "checkpoints")
    metrics = score(predictions, test, config, session_ids, results_dir)
    metrics["trace"] = save_trace(config, predictions, test, results_dir, figures_dir)
    draw_pipeline(figures_dir / "pipeline.pdf", config)
    metrics["evaluation_seconds"] = perf_counter() - started
    write_json(results_dir / "metrics.json", metrics)
    return metrics


def main():
    config = read_config()
    threads = config["runtime"]["cpu_threads"]
    configure_cpu(threads)
    results_dir = Path(config["runtime"]["results_dir"])
    figures_dir = Path(config["runtime"]["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=threads):
        metrics = evaluate(config, results_dir, figures_dir)
    comparison = metrics["primary_comparison"]
    gap = comparison["ridge_minus_chronological_pp"]
    lower, upper = comparison["lower_pp"], comparison["upper_pp"]
    print(f"Ridge minus chronological MLP MAE is {gap:.6f} pp (95% CI {lower:.6f}, {upper:.6f}).")


if __name__ == "__main__":
    main()
