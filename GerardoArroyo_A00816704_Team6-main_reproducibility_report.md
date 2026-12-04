# Reproducibility Assessment Report

## Repository assessed

**Project:** `GerardoArroyo_A00816704_Team6-main`  
**Experiment:** *Next-Block QBER Forecasting in a Simulated Link*  
**Assessment date:** 2026-12-03  
**Assessment scope:** Static inspection of the repository archive, source code, configuration, documentation, and included result artifacts. The experiment was **not re-executed** as part of this assessment.

---

## 1. Executive assessment

**Overall assessment: Strong, substantially reproducible minimal experiment bundle.**

The repository provides the expected core structure (`README.md`, `config.yaml`, `train.py`, `evaluate.py`, pinned `requirements.txt`, `src/`, `results/`, `figures/`, and `report/`) and implements a deterministic, CPU-oriented synthetic-data experiment. It is unusually complete for a compact research repository: configuration, data generation, split logic, preprocessing, model training, selection, evaluation, reported metrics, checkpoints, figures, and a technical report are aligned.

All minimum documentation areas requested for a reproducible experiment are covered either in the README, configuration, source code, result metadata, or technical report. The included artifacts support auditing of the recorded run, including configuration snapshots, exact session assignments, training/validation traces, model checkpoints, per-session errors, metrics, and generated figures.

The principal gaps are not blockers for a working reproduction, but they limit **portability, archival robustness, and automation**:

1. There is no lockfile or fully portable environment specification; the dependency file uses a CUDA-labelled PyTorch package although the experiment is documented as CPU-only.
2. The repository does not include automated tests or a one-command reproducibility target.
3. The report PDF is present, but the supplied LaTeX source does not include explicit build instructions or a TeX dependency specification.
4. Checkpoint/artifact retention is described but lacks a formal policy for versioning, checksums, and large-file external storage.
5. The README does not provide expected-output tolerances or a concise verification procedure for a successful rerun.

**Reproducibility readiness:** Suitable for controlled local reproduction on the documented Python/Windows CPU environment. With the recommended changes below, it would be stronger for cross-platform reproduction, CI validation, and long-term archival.

---

## 2. Evidence reviewed

| Area | Evidence examined |
|---|---|
| Project documentation | `README.md` and `report/conference_report.tex` |
| Runtime configuration | `config.yaml`, `requirements.txt`, and `results/run.json` |
| Data generation and preprocessing | `src/data.py` |
| Modeling and determinism controls | `src/models.py` and `train.py` |
| Evaluation protocol | `evaluate.py` and `results/metrics.json` |
| Result provenance | `results/run.json`, `results/partition.json`, checkpoints, CSV artifacts, and figures |
| Repository hygiene | directory structure and `.gitignore` |

---

## 3. Required repository structure

| Required element | Status | Evidence and assessment |
|---|---|---|
| `README.md` | Present | Documents the task, simulator, preprocessing, splits, models, metrics, results, execution commands, outputs, and storage behavior. |
| `config.yaml` | Present | Centralizes simulation, partition, model, evaluation, and runtime parameters. |
| `train.py` | Present | Regenerates partition/data, fits the baseline and neural models, selects hyperparameters, and writes run metadata/checkpoints. |
| `evaluate.py` | Present | Validates stored configuration/partition consistency, loads trained artifacts, scores the held-out test set, and writes metrics, tables, and figures. |
| `requirements.txt` or `environment.yml` | Present | Pins Python package versions and states the Python version and recorded platform. |
| `src/` | Present | Separates data preparation, model logic, and figure generation. |
| `results/` | Present | Includes result metadata, partition IDs, evaluation metrics, per-session errors, trace data, and checkpoints. |
| `figures/` | Present | Includes vector PDF figures and code to regenerate them. |
| `report/` | Present | Includes conference report PDF, LaTeX source, bibliography, presentation PDF, and project summary PDF. |

**Conclusion:** The required minimal reproducible experiment layout is fully present.

---

## 4. Reproducibility criteria audit

| Criterion | Status | Assessment |
|---|---|---|
| Dataset source and version | Satisfied | The experiment uses a synthetic dataset generated in `src/data.py`. Generator version `1.0.0`, simulation assumptions, dataset seed `104`, session count, block count, emissions, and state-transition probabilities are specified. No external dataset download is required. |
| Preprocessing and augmentations | Satisfied | Inputs use one training-derived scalar mean and population standard deviation. Targets remain on the original percent scale. The README explicitly states that no augmentation is used; the sorted-input transformation is documented as a controlled ablation. |
| Data split | Satisfied | Whole sessions are partitioned into 140 training, 30 validation, and 30 test sessions using seed `217`. The exact lists of session IDs are saved in `results/partition.json`. |
| Architecture and parameter count | Satisfied | The MLP is documented and implemented as `12 → 16 → 8 → 1`, with ReLU activations after both hidden layers and 353 trainable parameters. The Ridge baseline is also specified. |
| Objective | Satisfied | The MLP uses raw-output MAE / L1 loss; Ridge minimizes its stated squared-residual plus L2-penalty objective. Prediction clipping for validation and test scoring is documented and implemented. |
| Optimizer and schedule | Satisfied | Adam is used for the MLP with learning-rate search over three values, a constant learning rate per fit, 60 maximum epochs, and patience of 10 epochs. Ridge alpha search candidates are recorded. |
| Batch size | Satisfied | Configured and documented as 256. |
| Steps or epochs | Satisfied | Maximum epochs and early-stopping patience are configured; actual best epochs and epochs run are preserved in `results/run.json`. |
| Hardware | Satisfied | The recorded run identifies Windows 11, Intel Core i5-11400H at 2.70 GHz, and one computation thread. |
| Random seeds | Satisfied | Simulator, partition, MLP initialization/shuffle, and bootstrap seeds are centralized or recorded: 104, 217, 13/29/47, and 331. |
| Evaluation protocol | Satisfied | Session-weighted test MAE, seed-wise summaries, a paired session bootstrap with 10,000 resamples, 95% confidence interval, stable/transition diagnostic, and trace-selection rule are documented and implemented. |
| Reproduction commands | Satisfied | The README provides install, training, evaluation, and notebook execution commands. |
| Checkpoint / large-artifact storage policy | Partially satisfied | The README explains that checkpoints are regenerated by training and that included artifacts document the measured run. However, it does not define versioned releases, checksums, external storage, or a threshold/policy for large artifacts. |

---

## 5. Experiment traceability

### 5.1 Data provenance

The project is self-contained with respect to data. `build_windows()` regenerates every synthetic session from a fixed NumPy `SeedSequence`; each session receives an independent reproducible child stream. This is a strong design choice because raw generated data need not be stored to reproduce the experiment.

The simulator uses a two-state latent regime with binomial observation noise. Its version and all numerical assumptions are in `config.yaml`. The report correctly describes the evidence as simulated and separates the motivating QKD literature from the synthetic assumptions.

### 5.2 Split integrity

Session-level splitting occurs before construction of sliding windows. This avoids leakage caused by overlapping histories from a common session appearing across train, validation, and test sets. The implementation stores the resulting IDs and evaluation verifies that the configuration and partition match the saved training run before test scoring.

### 5.3 Training provenance

`train.py` records:

- The complete resolved configuration.
- OS, processor name, Python version, and core package versions.
- Training-only scaling statistics.
- Ridge validation trials and selected alpha.
- MLP learning-rate trials, per-epoch validation MAE, selected learning rate, seeds, parameter count, best epoch, total epochs, and per-fit elapsed time.
- Model coefficients/weights in `results/checkpoints/`.

This provides a strong audit trail for a small experiment.

### 5.4 Evaluation provenance

`evaluate.py` recreates the test data from the configuration, uses the saved scaler/checkpoints, emits summary metrics and per-session errors, and regenerates the reported figures. This clean separation between fitting and held-out evaluation is appropriate.

The bundled `metrics.json` records the reported test outcomes, including Ridge MAE (1.2662 pp), chronological MLP mean MAE (1.1147 pp), paired mean improvement (0.1515 pp), and its 95% bootstrap interval `[0.1381, 0.1651]` pp.

---

## 6. Strengths

1. **Complete minimal experiment bundle.** The repository follows the requested structure and includes both implementation and research documentation.
2. **Self-contained synthetic data.** No inaccessible proprietary dataset or external download prevents reruns.
3. **Central configuration.** Key experimental choices are exposed in `config.yaml`, reducing hidden parameters.
4. **Leakage-aware evaluation design.** Session-level splitting prevents overlap-induced train/test contamination.
5. **Determinism measures.** CPU thread counts are fixed, deterministic PyTorch algorithms are requested, and seeds are explicit.
6. **Machine-readable provenance.** `run.json`, `metrics.json`, `partition.json`, CSV outputs, and checkpoints enable direct inspection beyond the prose report.
7. **Selection/evaluation separation.** Hyperparameters are selected with validation sessions and final metrics are computed only on held-out sessions.
8. **Strong reporting of uncertainty.** The paired, session-level bootstrap aligns with the split unit and preserves the session as the independent resampling unit.
9. **Regenerable figures.** Figure generation is source-controlled and integrated into evaluation.
10. **Scope is clearly bounded.** The documentation explicitly avoids treating simulated QBER outcomes as real-link validation.

---

## 7. Gaps and recommendations

The following improvements are ordered by expected impact on long-term and cross-platform reproducibility.

### Priority 1 — Environment portability and deterministic installation

| Gap | Impact | Recommendation |
|---|---|---|
| No `environment.yml`, lockfile, or hashed dependency lock. | Package installation may differ over time or across platforms, particularly for binary dependencies. | Provide either a conda `environment.yml` plus a lockfile, or a `pyproject.toml` with a lockfile. For pip workflows, consider `pip-tools` generated requirements with hashes. |
| `requirements.txt` requests `torch==2.11.0+cu128` and adds a CUDA wheel index, while the experiment is documented as CPU-only. | The package may be unnecessary, less portable, or unavailable for some environments. | Provide a CPU-specific requirements file (for example, `requirements-cpu.txt`) or document why the CUDA-labelled wheel is intentionally required despite CPU execution. |
| The runtime is recorded after training, but operating-system and hardware requirements are not summarized as a supported-environment matrix. | Users may not know whether results are expected to be identical outside Windows. | Add a small README section stating the verified platform, supported platforms, CPU-only expectation, and expected numerical tolerance across platforms. |

### Priority 2 — Automated reproducibility verification

| Gap | Impact | Recommendation |
|---|---|---|
| No one-command reproduction target. | Users must manually run commands in sequence and understand output dependencies. | Add a `Makefile`, `justfile`, PowerShell script, or Python entrypoint such as `python reproduce.py --clean` that runs training then evaluation. |
| No automated tests. | Regression errors in data generation, split integrity, deterministic behavior, and metric schema could go undetected. | Add `pytest` tests for deterministic session simulation, non-overlapping partitions, expected window counts, model parameter count, and evaluation output schema. |
| No expected-output verification procedure. | A user can execute the scripts without a clear criterion for success. | Document expected key outputs and allowable tolerance, e.g., confirm `metrics.json` contains the stated values within an appropriate numerical tolerance. |
| No CI workflow. | Repository changes are not automatically checked in a clean environment. | Add a GitHub Actions workflow that installs the CPU environment, runs unit tests, and executes a reduced smoke experiment or the full experiment if runtime remains low. |

### Priority 3 — Artifact governance

| Gap | Impact | Recommendation |
|---|---|---|
| Checkpoint policy is operational but informal. | Future larger checkpoints could be omitted, replaced, or become hard to match to a run. | Add an `ARTIFACTS.md` or README subsection stating which artifacts are committed, regenerated, ignored, archived externally, and retained for each release. |
| No checksums for result artifacts/checkpoints. | Integrity cannot be independently verified after transfer or archival. | Publish SHA-256 checksums for configuration, result JSON, and checkpoint files, preferably in a manifest such as `results/manifest.sha256`. |
| No explicit run identifier or source revision stored in results. | It is harder to map artifacts to the exact source state that produced them. | Record Git commit SHA, repository version/tag, timestamp in ISO 8601 UTC, and command line in `run.json`. |
| Existing `.gitignore` is a generic template and does not state the intended treatment of `results/`, figures, or model artifacts. | Contributors may make inconsistent version-control decisions. | Add project-specific comments or rules describing which generated outputs are intentionally versioned. |

### Priority 4 — Documentation and report build instructions

| Gap | Impact | Recommendation |
|---|---|---|
| The report source exists but there are no explicit LaTeX build instructions. | Rebuilding the PDF may fail or be inconvenient on another machine. | Add report prerequisites and a documented command (e.g., `latexmk -pdf conference_report.tex`) plus the expected output path. |
| The README does not explicitly distinguish bitwise reproduction from numerical reproduction. | Users may assume cross-platform byte-identical artifacts. | State whether the target is identical metrics on the documented platform or tolerance-based numerical agreement elsewhere. |
| No data/result schema documentation. | Downstream users must infer JSON and CSV fields from code. | Add concise schemas or tables for `run.json`, `metrics.json`, `session_errors.csv`, and `trace.csv`. |
| The notebook is useful but not treated as a reproducibility boundary. | Notebook output can drift from scripts or be executed out of order. | State that scripts are the canonical workflow and classify the notebook as a convenience frontend; optionally clear notebook outputs before release. |

### Priority 5 — Research-protocol extensions

| Gap | Impact | Recommendation |
|---|---|---|
| Only one simulator configuration is evaluated. | The conclusion is conditional on a single synthetic process. | Add a configuration sweep over transition probabilities, error rates, and block sizes, with aggregate reporting across configurations. |
| Three MLP seeds provide limited training-variance characterization. | Uncertainty from model fitting is only partially characterized. | For an expanded study, increase seeds and/or repeat the entire data-generation and split process across independent replicates. |
| Ridge and MLP use different training losses. | The observed comparison is between complete procedures, not architecture alone. | Preserve this choice if scientifically intended, but explicitly add a squared-loss MLP or MAE-trained linear baseline as sensitivity analyses. |

---

## 8. Suggested reproducibility acceptance procedure

A future release should allow an independent reviewer to perform the following sequence:

1. Create the documented CPU environment using a locked specification.
2. Clone or extract the repository at a tagged commit.
3. Run a single reproduction command from the repository root.
4. Confirm that the command generates `results/run.json`, `results/metrics.json`, `results/partition.json`, CSV outputs, checkpoints, and the two PDF figures.
5. Compare the selected hyperparameters and central metrics against documented expected values under declared tolerances.
6. Validate artifact hashes and confirm the source revision recorded in `run.json`.
7. Optionally build the technical report from its LaTeX source using documented report dependencies.

---

## 9. Final verdict

This repository is a **well-documented and reproducible compact computational experiment**. It meets the required repository structure and covers the requested scientific and technical documentation elements: synthetic dataset source/version, preprocessing, no-augmentation policy, session-level data split, architecture and parameter count, objectives, optimizer/schedule, batch size, epochs/early stopping, hardware, seeds, evaluation protocol, reproduction commands, and checkpoint handling.

The repository is ready for local reproduction of the documented CPU experiment. The highest-value next steps are to add a portable locked CPU environment, automated tests and CI, an expected-output verification target, formal artifact metadata/checksums, and report-build instructions. These changes would elevate the package from a strong course/research submission to a more durable, review-ready reproducibility artifact.
