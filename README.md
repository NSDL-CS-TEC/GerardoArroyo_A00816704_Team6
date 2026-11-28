# Next-Block QBER Forecasting in a Simulated Link

This CPU experiment compares a linear Ridge autoregression, a chronological multilayer perceptron (MLP), and an MLP trained on ascending-sorted histories. Each model forecasts the next observed quantum bit error rate (QBER) in a synthetic link with persistent error regimes.

## Project Formulation

1. **Doctoral context.** Time-varying measurement errors matter for characterizing and monitoring quantum key distribution (QKD) links. Zahidy et al. observed short-term QBER fluctuations and sporadic jumps during a field trial. This preliminary study connects stochastic processes, computational experiment design, photonics for QKD, and QKD to secure quantum communications research. [Zahidy et al. (2024)](https://doi.org/10.1038/s41534-023-00800-x)
2. **Sub-objective.** Forecast the next observed block's QBER using the preceding 12 block measurements.
3. **Inputs, target, and conditioning.** A history consists of 12 observed QBER values from one session, and the target is that session's next observed value. Both are measured on the 0–100 percent scale. Forecasts condition on the past observations alone. Session identifiers define splits and group retrospective errors. Simulated state labels identify transitions for retrospective evaluation.
4. **Research motivation.** Establish a small benchmark for whether a nonlinear model's forecast accuracy justifies its added complexity under changing error conditions. The configurable generator and session-based evaluation protocol can inform later doctoral work with appropriate measured link telemetry. The publication topic remains open.
5. **Learning formulation.** Supervised one-step-ahead regression produces a point forecast from a fixed history. Ridge applies one fixed set of coefficients. The MLP can change the influence of earlier observations depending on the history.
6. **Primary hypothesis.** On held-out simulated sessions with changing error regimes, the chronological MLP has lower next-block mean absolute error (MAE) than Ridge with the same chronological inputs.
7. **Success criterion.** Support for the hypothesis requires a strictly positive lower endpoint of the paired 95% session-bootstrap confidence interval for the mean Ridge-minus-MLP improvement. Test sessions are reserved for final evaluation.

## Synthetic data and preprocessing

NumPy generator version 1.0.0 in `src/data.py` regenerates data from `config.yaml` with dataset seed 104 and an independent random stream per session. It simulates 200 independent sessions of 200 ordered blocks. Each block contains 200 compared bits. The hidden state starts at the stationary high-state probability of 0.20. The per-block switch probability is 0.03 from low to high and 0.12 from high to low. The generator draws the current block's binomial error count using probabilities 0.02 and 0.07 in the two states, then draws the next state. These settings are simulation assumptions. The field trial motivates temporal variation. Gilbert's burst-noise model motivates the use of persistent states. [Gilbert (1960)](https://doi.org/10.1002/j.1538-7305.1960.tb03959.x)

$$
e_t\mid s_t\sim\operatorname{Binomial}(200,p_{s_t}),\qquad
q_t=100\frac{e_t}{200}.
$$

Partition seed 217 assigns whole session IDs before constructing windows. In each session, the zero-based target index $t$ ranges from 12 to 199. Each history has the preceding 12 observations in ascending time order.

$$
\mathbf{x}_t=(q_{t-12},\ldots,q_{t-1}),\qquad y_t=q_t.
$$

| Partition | Sessions | Examples |
|---|---:|---:|
| Training | 140 | 26,320 |
| Validation | 30 | 5,640 |
| Test | 30 | 5,640 |

One scalar mean and population standard deviation come from all chronological training history entries. Every partition and method uses the same transformation, $\mathbf{z}_t=(\mathbf{x}_t-\mu)/\sigma$. Targets stay on the original percent scale. The experiment uses no augmentation. The sorted-input MLP receives each history's same 12 values in ascending numerical order, removing the direct association between a value and its recency. Sorting a history preserves its target, session, and retrospective transition flag.

## Models and selection

Ridge uses scikit-learn's deterministic SVD solver and an unpenalized intercept. Its fitting objective adds an $\ell_2$ coefficient penalty to the sum of squared residuals. Validation MAE selects $\alpha$ from $\{0.1,1.0,10.0\}$. A fixed-coefficient model supplies a compact test of how much the same lagged observations can explain linearly. [Hoerl and Kennard (1970)](https://doi.org/10.1080/00401706.1970.10488634)

$$
\min_{\mathbf{w},b}\sum_{i=1}^{n}(y_i-\mathbf{w}^{\mathsf T}\mathbf{z}_i-b)^2
+\alpha\lVert\mathbf{w}\rVert_2^2.
$$

The PyTorch MLP has biased fully connected layers of widths $12\to16\to8\to1$, ReLU after the first two layers, a linear output, and 353 trainable parameters. Inputs have shape $B\times12$. Outputs and targets have shape $B\times1$. Adam minimizes MAE on raw float32 predictions, with batches of 256 for at most 60 epochs and a constant learning rate for each run. The earliest best weights are restored after training, with early stopping triggered by 10 consecutive epochs without a strict validation improvement.

$$
\mathcal{L}(\theta)=\frac1B\sum_{i=1}^B\lvert y_i-f_\theta(\mathbf{z}_i)\rvert.
$$

The chronological model's seed-13 validation search tests learning rates $\{0.0003,0.001,0.003\}$. Both MLP variants use the selected rate and run individually with seeds 13, 29, and 47, using each seed for initialization and epoch shuffling in both variants. Both model families resolve validation ties using the first configured candidate. Predictions are clipped to $[0,100]$ for validation and test scoring. Training uses deterministic CPU operations where available.

## Evaluation

The primary MAE weights sessions equally and is reported in percentage points (pp). Neural means and sample standard deviations summarize the independently scored seed runs. For each test session, the paired improvement is its Ridge MAE minus the mean of its three chronological MLP MAEs. The 95% interval takes the 2.5th and 97.5th percentiles of 10,000 paired resamples of 30 sessions with replacement, with bootstrap seed 331. It describes test-session variation conditional on the simulator and fitted runs. Seed variation is reported separately.

The diagnostic reports counts and errors for targets with an unchanged or switched hidden state. The trace takes the first eligible transition in the lowest test session ID with a transition, showing up to 12 preceding and 24 following eligible targets. Sampling noise, two regimes, and fixed block bit counts limit interpretation to this benchmark. Evaluation with appropriate measured QKD link telemetry is the next step.

## Measured results

Validation selected $\alpha=0.1$ and a learning rate of $0.003$. The held-out results use 30 sessions and 5,640 targets.

| Method | Seed 13 MAE (pp) | Seed 29 MAE (pp) | Seed 47 MAE (pp) | Test MAE (pp) | Seed SD (pp) |
|---|---:|---:|---:|---:|---:|
| Ridge | n/a | n/a | n/a | 1.2662 | n/a |
| Chronological MLP | 1.1141 | 1.1153 | 1.1147 | 1.1147 | 0.0006 |
| Sorted-input MLP | 1.4689 | 1.4663 | 1.4613 | 1.4655 | 0.0039 |

The chronological MLP reduced MAE by 0.1515 pp relative to Ridge. The paired 95% interval was $[0.1381,0.1651]$ pp, which supports the primary hypothesis. Sorting increased MLP MAE by 0.3508 pp overall. The chronological MLP had the lowest pooled MAE on stable targets (0.9351 pp over 5,371 targets) and the highest pooled MAE on transition targets (4.7001 pp over 269 targets). The chronological MLP is the preferred model for average next-block MAE on this benchmark. Transition performance warrants separate evaluation when the objective is to monitor abrupt changes.

## Reproduction

Use the Python version specified in [requirements.txt](requirements.txt). Install the listed packages from the project root in the environment that will run the project.

```text
python -m pip install -r requirements.txt
```

Run both commands with the same Python environment.

```text
python train.py --config config.yaml
python evaluate.py --config config.yaml
```

To repeat from an empty results location, move the existing `results/` directory outside the repository before running the two experiment commands. Training creates the results directory, fits on training sessions, selects on validation sessions, and saves the partition, scaling statistics, validation outcomes, settings, and checkpoints. Evaluation verifies the saved configuration and partition, loads the selected fits, scores the test sessions, and regenerates the results and figures. The bundled small result files document the measured run. The local `results/checkpoints/` directory is regenerated by training.

### Notebook

After installing the packages above, launch Jupyter Notebook from the project root.

```text
python -m notebook qber_forecasting.ipynb
```

Select the Python kernel for the environment where you installed the packages and run all cells in order. The notebook runs `train.py` and `evaluate.py` with that kernel's Python.

The notebook uses the kernel's working directory as the project root by default. The optional `QBER_PROJECT_ROOT` environment variable selects a different project directory.

### Output files

| Artifact | Contents |
|---|---|
| `results/run.json` | Software and hardware, elapsed time, preprocessing, settings, and validation results |
| `results/checkpoints/` | Ridge coefficients and trained MLP weights, regenerated by `train.py` |
| `results/partition.json` | Session IDs for each partition |
| `results/metrics.json` | Primary and per-seed MAEs, confidence interval, ablation, and diagnostic |
| `results/session_errors.csv` | Per-session errors and paired improvements |
| `results/trace.csv` | Observations and predictions for the selected trace |
| `figures/` | Vector pipeline and forecast trace |
| `report/` | Conference report (.pdf, .tex and .bib), presentation and project summary |
