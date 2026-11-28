import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml


@dataclass(frozen=True)
class Windows:
    histories: np.ndarray
    targets: np.ndarray
    session_ids: np.ndarray
    target_blocks: np.ndarray
    transitions: np.ndarray


def read_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    arguments = parser.parse_args()
    with arguments.config.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def make_partition(config):
    session_count = config["simulation"]["sessions"]
    settings = config["partition"]
    sizes = [settings[f"{name}_sessions"] for name in ("train", "validation", "test")]
    if min(sizes) <= 0 or sum(sizes) != session_count:
        raise ValueError("Partition sizes must be positive and sum to the number of sessions.")
    session_ids = np.random.default_rng(settings["seed"]).permutation(session_count)
    groups = np.split(session_ids, np.cumsum(sizes)[:-1])
    return {
        name: sorted(group.tolist())
        for name, group in zip(("train", "validation", "test"), groups)
    }


def simulate_session(simulation, stream):
    rng = np.random.default_rng(stream)
    bits = simulation["compared_bits"]
    blocks = simulation["blocks_per_session"]
    error_probabilities = (
        simulation["low_error_probability"],
        simulation["high_error_probability"],
    )
    switch_probabilities = (
        simulation["low_to_high_probability"],
        simulation["high_to_low_probability"],
    )
    high = int(rng.random() < simulation["initial_high_probability"])
    counts = np.empty(blocks, dtype=np.int64)
    states = np.empty(blocks, dtype=np.int8)
    for index in range(blocks):
        states[index] = high
        counts[index] = rng.binomial(bits, error_probabilities[high])
        if index + 1 < blocks and rng.random() < switch_probabilities[high]:
            high = 1 - high
    return 100.0 * counts / bits, states


def build_windows(simulation, session_ids):
    history = simulation["history_length"]
    blocks = simulation["blocks_per_session"]
    if not 1 <= history < blocks:
        raise ValueError("History length must leave at least one eligible target.")
    streams = np.random.SeedSequence(simulation["seed"]).spawn(simulation["sessions"])
    sessions = [simulate_session(simulation, streams[session_id]) for session_id in session_ids]
    rates, states = (np.stack(sequence) for sequence in zip(*sessions))
    histories = np.lib.stride_tricks.sliding_window_view(rates[:, :-1], history, axis=1)
    return Windows(
        histories.reshape(-1, history),
        rates[:, history:].reshape(-1),
        np.repeat(session_ids, blocks - history),
        np.tile(np.arange(history, blocks), len(session_ids)),
        (states[:, history:] != states[:, history - 1:-1]).reshape(-1),
    )


def fit_scaler(histories):
    center = float(histories.mean())
    scale = float(histories.std(ddof=0))
    if not np.isfinite(center) or not np.isfinite(scale) or scale <= 0:
        raise ValueError("Training observations must have a finite mean and positive deviation.")
    return {"mean": center, "population_standard_deviation": scale}


def transform(histories, scaler, *, sorted_input=False):
    if sorted_input:
        histories = np.sort(histories, axis=1)
    return (histories - scaler["mean"]) / scaler["population_standard_deviation"]
