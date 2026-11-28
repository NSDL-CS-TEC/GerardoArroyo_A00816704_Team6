from copy import deepcopy
from time import perf_counter

import numpy as np
import torch
from torch import nn


def make_mlp(input_width, hidden_widths):
    first, second = hidden_widths
    return nn.Sequential(
        nn.Linear(input_width, first, dtype=torch.float32),
        nn.ReLU(),
        nn.Linear(first, second, dtype=torch.float32),
        nn.ReLU(),
        nn.Linear(second, 1, dtype=torch.float32),
    )


def configure_cpu(threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(threads)
    torch.use_deterministic_algorithms(True)


def clipped_predictions(raw_predictions):
    predictions = np.asarray(raw_predictions, dtype=np.float64)
    if not np.isfinite(predictions).all():
        raise ValueError("Model output contains a nonfinite prediction.")
    return np.clip(predictions, 0.0, 100.0)


def predict_mlp(model, features):
    model.eval()
    with torch.inference_mode():
        return model(torch.as_tensor(features, dtype=torch.float32)).flatten().numpy()


def fit_mlp(train_features, train_targets, validation_features, validation_targets,
            settings, learning_rate, seed):
    started = perf_counter()
    torch.manual_seed(seed)
    shuffle = torch.Generator(device="cpu").manual_seed(seed)
    model = make_mlp(train_features.shape[1], settings["hidden_widths"])
    features = torch.as_tensor(train_features, dtype=torch.float32)
    targets = torch.as_tensor(train_targets, dtype=torch.float32).reshape(-1, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_function = nn.L1Loss()
    scores = []
    best_score = float("inf")
    best_epoch = 0
    for epoch in range(1, settings["max_epochs"] + 1):
        model.train()
        ordering = torch.randperm(len(features), generator=shuffle)
        for batch in ordering.split(settings["batch_size"]):
            optimizer.zero_grad()
            loss = loss_function(model(features[batch]), targets[batch])
            loss.backward()
            optimizer.step()
        prediction = clipped_predictions(predict_mlp(model, validation_features))
        score = float(np.abs(validation_targets - prediction).mean())
        scores.append(score)
        if score < best_score:
            best_score = score
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
        if epoch - best_epoch >= settings["patience"]:
            break
    model.load_state_dict(best_state)
    return model, {
        "initialization_seed": seed,
        "shuffle_seed": seed,
        "learning_rate": learning_rate,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "best_epoch": best_epoch,
        "epochs_run": len(scores),
        "best_validation_mae_pp": best_score,
        "validation_mae_by_epoch_pp": scores,
        "fit_seconds": perf_counter() - started,
    }
