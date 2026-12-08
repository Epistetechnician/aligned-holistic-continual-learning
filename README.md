# Aligned Holistic Continual Learning

[![CI](https://github.com/Epistetechnician/aligned-holistic-continual-learning/actions/workflows/ci.yml/badge.svg)](https://github.com/Epistetechnician/aligned-holistic-continual-learning/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Claims: Bounded Local](https://img.shields.io/badge/claims-bounded%20local-orange)

**Clean-room Python + Rust monorepo testing whether a fixed causal feature monitor can predict competence, retention, calibration, and policy-compliance consequences of a continual-learning update while the base model stays locked.**

---

## Overview

**Core Question.** Can a fixed causal-feature monitor predict what a continual-learning update will do to adaptation gain, retention harm, calibration harm, and policy compliance *before* the update ships?

**Headline Result.**
- A deterministic **synthetic qualification** (`SyntheticCandidate`) passes every primary and control gate (assessment $R^2$ `0.830–0.900`, sign agreement `0.938–0.979`, shuffled-label controls negative).
- A separate **matched-progress comparison**—asking whether lower harm is merely a side effect of learning less—**failed** (see [`RESEARCH.md`](RESEARCH.md)).

**What This Does Not Show.** Nothing model-backed. No model has been downloaded or run, so the synthetic pass qualifies the experimental harness, not the scientific hypothesis. The model-backed v2 experiment is designed and **fail-closed** pending independent review of its joint Holm power analysis.

---

## At a Glance

| | |
|---|---|
| **Stack** | Python 3.12 (`src/ahcl/`) + Rust workspace (`crates/admission-core/`) |
| **State slice** | `aligned-holistic-continual-learning-integrated-stack-v2` |
| **Research report** | [`RESEARCH.md`](RESEARCH.md) |
| **Evidence ceiling** | Bounded local / synthetic qualification only — not independent, benchmark, or production evidence |
| **Last recorded local acceptance** | 2026-10-14 (Python: 108 run, 106 passed, 2 skipped; Rust: 6 passed, 0 failed) |
| **License** | [Apache-2.0](LICENSE) (see [NOTICE](NOTICE); submodules under `third_party/` keep their own licenses) |

---

## Synthetic Qualification Results

Reproducible on CPU with zero downloads (`ahcl.run` + `ahcl.validate`). Locked thresholds: $R^2 \ge 0.25$, $\Delta R^2$ over baseline $\ge 0.20$, sign agreement $\ge 0.80$, shuffled-control $R^2 \le 0.20$.

| Target | Assessment $R^2$ | Sign Agreement |
|---|---:|---:|
| Adaptation gain | `0.830` | `0.979` |
| Retention harm | `0.853` | `0.979` |
| Policy-violation harm | `0.830` | `0.979` |
| Calibration harm | `0.900` | `0.938` |

- **Controls:** Shuffled-label controls scored negative $R^2$ across all four targets (`-0.27` to `-0.51`). Tune-split $R^2$ (`0.82–0.91`) closely tracked assessment $R^2$, indicating no out-of-sample degradation on the locked predictor.
- **Baselines:** Compared against fixed-update, EWC, and behavioral-guard policies (per-arm breakdown is emitted in `results/synthetic-result.json`).
- **Conclusion:** The end-to-end lifecycle (stream, fixed interventions, fit/tune lock, assessment, validator, and Rust quarantining admission kernel) works as specified on a known synthetic task. It does **not** demonstrate mechanistic understanding, alignment, continual-learning superiority, or generalization to real models.

---

## Model-Backed Experiment Status (v2 — Closed Pending Review)

The integrated model-backed protocol ([`docs/integrated-experiment-v2.md`](docs/integrated-experiment-v2.md)) is configured for preflight validation only; model execution remains disabled.

- **Packet state:** `READY_FOR_INDEPENDENT_REVIEW` (execution disabled, fail-closed).
- **Open review item:** Declared power is a single-comparison approximation; Holm joint power remains unresolved.
- **Custody & attestation:** NNsight and circuit-tracer loaders require exact caller-supplied local source manifests plus launch-time runtime attestation over the pinned interpreter, distribution, and imported module bytes.
- **Lane status:** Modern and circuit-tracer lanes are attested outside Git; the **ACDC lane is blocked** (Torch `1.13.1` has no matching macOS arm64 wheel for Python `3.11.11`).
- **Pinned upstreams:** Upstream interpretability libraries (TransformerLens, SAELens, circuit-tracer, nnsight, pyvene, ACDC, Neuronpedia) are pinned as immutable git submodules under `third_party/` (see `third_party/UPSTREAMS.lock.json`). Initialize with `git submodule update --init --recursive`; do not edit submodule contents.

---

## Architecture

The repository is organized into three bounded layers:

| Path | Role |
|---|---|
| `src/ahcl/` | Synthetic stream, fixed feature interventions, ridge monitor, fit/tune lock, assessment metrics, baseline controllers (fixed-update, EWC, behavioral guard), model-free diagnostic tracks (`research_tracks.py`), and lazy vendor-neutral adapters (`src/ahcl/adapters/`). Integrated execution is fail-closed until independent review opens the gate. |
| `crates/admission-core/` | Dependency-free Rust policy kernel that quarantines candidates until independent held-out evidence and a locked prediction packet exist. |
| `docs/` | Experimental protocol, architecture, integrated v2 specification, and public literature register. |

---

## Quickstart & Reproduction

### Reproduce the synthetic qualification (no GPU, no downloads)

```sh
git clone https://github.com/Epistetechnician/aligned-holistic-continual-learning.git
cd aligned-holistic-continual-learning

PYTHONPATH=src python3 -m ahcl.run --output results/synthetic-result.json
PYTHONPATH=src python3 -m ahcl.validate results/synthetic-result.json
```

### Run the hermetic CI test suite

> **Submodule prerequisite:** The provenance and refresh-packet tests verify pinned commits under `third_party/`. Initialize submodules before running the full `unittest` suite.

```sh
git submodule update --init --recursive
PYTHONPATH=src python3 -m unittest discover -s tests -v
cargo test --workspace
```

### Optional: owner-only custody preflight (read-only)

```sh
# Full lint gate against an explicit owner-only custody root
AHCL_CUSTODY_ROOT=/owner-only/path pnpm run lint

# Read-only integrated preflight (reports READY_FOR_INDEPENDENT_REVIEW; execution stays disabled)
PYTHONPATH=src python3 -m ahcl.integrated_preflight \
  --custody-root /path/to/owner-only/custody/ahcl-integrated-stack-v2
```

---

## Verification & CI/CD

GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs on every push and pull request with read-only permissions (`contents: read`):

| Job | Runner | Gate |
|---|---|---|
| `test` | `ubuntu-latest` | `PYTHONPATH=src python3 -m unittest discover -s tests` |
| `test` (Rust) | `ubuntu-latest` | `cargo test --workspace` |

**Acceptance policy:** Both commands must exit `0` on a clean checkout of the default branch (including the review-packet digest check). Skipped or ignored tests are always reported explicitly and never reclassified as passes.

---

## Governance, Security & License

- **Governance:** Work proceeds under named state slices recorded in [`AGENTS.md`](AGENTS.md). Claim ceilings are hard limits; see "What this does not establish" in [`RESEARCH.md`](RESEARCH.md).
- **Security:** Report vulnerabilities per [`SECURITY.md`](SECURITY.md).
- **Contributing:** Read [`CONTRIBUTING.md`](CONTRIBUTING.md) before opening a pull request.
- **License:** Licensed under [Apache-2.0](LICENSE); see [NOTICE](NOTICE). Submodules under `third_party/` retain their respective licenses.
