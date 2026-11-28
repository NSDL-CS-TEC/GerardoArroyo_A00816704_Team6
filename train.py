import platform
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from src.data import build_windows, fit_scaler, make_partition, read_config, transform, write_json
from src.models import clipped_predictions, configure_cpu, fit_mlp


def cpu_name():
    if platform.system() == "Windows":
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition(":")
            if key.strip() == "model name":
                return value.strip()
    return platform.processor() or platform.machine()


def fit_ridge(train_features, train_targets, validation_features, validation_targets, alphas):
    fits = []
    trials = []
    for alpha in alphas:
        started = perf_counter()
        model = Ridge(alpha=alpha, fit_intercept=True, solver="svd")
        model.fit(train_features, train_targets)
        prediction = clipped_predictions(model.predict(validation_features))
        trials.append({
            "alpha": alpha,
            "validation_mae_pp": float(np.abs(validation_targets - prediction).mean()),
            "fit_seconds": perf_counter() - started,
        })
        fits.append(model)
    best = min(range(len(trials)), key=lambda index: trials[index]["validation_mae_pp"])
    return fits[best], trials


def train(config, results_dir):
    started = perf_counter()
    simulation = config["simulation"]
    partition = make_partition(config)
    training = build_windows(simulation, partition["train"])
    validation = build_windows(simulation, partition["validation"])
    scaler = fit_scaler(training.histories)
    train_chronological = transform(training.histories, scaler)
    validation_chronological = transform(validation.histories, scaler)
    train_sorted = transform(training.histories, scaler, sorted_input=True)
    validation_sorted = transform(validation.histories, scaler, sorted_input=True)
    ridge, ridge_trials = fit_ridge(
        train_chronological, training.targets, validation_chronological, validation.targets,
        config["ridge"]["alphas"],
    )
    settings = config["mlp"]
    search_runs = [
        fit_mlp(train_chronological, training.targets, validation_chronological,
                validation.targets, settings, rate, settings["search_seed"])
        for rate in settings["learning_rates"]
    ]
    selected_model, selected_trial = min(
        search_runs, key=lambda run: run[1]["best_validation_mae_pp"],
    )
    rate = selected_trial["learning_rate"]
    variants = {
        "chronological": (train_chronological, validation_chronological),
        "sorted": (train_sorted, validation_sorted),
    }
    mlp_runs = {}
    with TemporaryDirectory(dir=results_dir) as temporary:
        staging = Path(temporary)
        checkpoints = staging / "checkpoints"
        checkpoints.mkdir()
        np.savez(checkpoints / "ridge.npz", coefficients=ridge.coef_, intercept=ridge.intercept_)
        for variant, (train_features, validation_features) in variants.items():
            mlp_runs[variant] = {}
            for seed in settings["seeds"]:
                if variant == "chronological" and seed == settings["search_seed"]:
                    model, trial = selected_model, selected_trial
                else:
                    model, trial = fit_mlp(train_features, training.targets, validation_features,
                                           validation.targets, settings, rate, seed)
                torch.save(model.state_dict(), checkpoints / f"{variant}_{seed}.pt")
                mlp_runs[variant][str(seed)] = trial
        write_json(staging / "partition.json", partition)
        write_json(staging / "run.json", {
            "config": config,
            "hardware": {
                "cpu": cpu_name(),
                "system": platform.platform(),
                "cpu_threads": config["runtime"]["cpu_threads"],
            },
            "software": {
                "python": platform.python_version(),
                **{package: version(package) for package in (
                    "numpy", "scipy", "scikit-learn", "torch", "PyYAML", "matplotlib", "threadpoolctl",
                )},
            },
            "scaler": scaler,
            "ridge": {"selected_alpha": ridge.alpha, "validation_trials": ridge_trials},
            "mlp": {
                "selected_learning_rate": rate,
                "learning_rate_trials": [trial for _, trial in search_runs],
                "runs": mlp_runs,
            },
            "training_seconds": perf_counter() - started,
        })
        (results_dir / "run.json").unlink(missing_ok=True)
        final_checkpoints = results_dir / "checkpoints"
        final_checkpoints.mkdir(exist_ok=True)
        for checkpoint in checkpoints.iterdir():
            checkpoint.replace(final_checkpoints / checkpoint.name)
        (staging / "partition.json").replace(results_dir / "partition.json")
        (staging / "run.json").replace(results_dir / "run.json")
    return ridge.alpha, rate


def main():
    config = read_config()
    threads = config["runtime"]["cpu_threads"]
    configure_cpu(threads)
    results_dir = Path(config["runtime"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=threads):
        alpha, rate = train(config, results_dir)
    print(f"Validation selected Ridge alpha {alpha:g} and MLP learning rate {rate:g}.")


if __name__ == "__main__":
    main()
