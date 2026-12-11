# alpha-engine-backtester

> Part of [**Crucible**](https://nousergon.ai) — a [Nous Ergon](https://nousergon.ai) product: a harness for rigorous AI/ML experiments in finance, an equity research-and-trading system instrumented end-to-end. Repo and S3 names use the underlying project codename `alpha-engine`.

[![Part of Crucible](https://img.shields.io/badge/Part_of-Crucible-1a73e8?style=flat-square)](https://nousergon.ai)
[![Phase 2 · Reliability](https://img.shields.io/badge/Phase_2-Reliability-e9c46a?style=flat-square)](https://github.com/nousergon/nousergon-docs#phase-trajectory)
[![License: AGPL-3.0-only](https://img.shields.io/github/license/nousergon/crucible-backtester)](LICENSE)

## What this is

`alpha-engine-backtester` is the **weekly evaluator and autonomous parameter optimizer** for the Crucible trading system — a backtesting and system-evaluation harness for finance, written in Python. It combines:

- **Signal quality evaluation** — accuracy at 10d/30d, regime-conditional breakdowns, score-bucket analysis, sub-score attribution from the `score_performance` table
- **Autonomous config auto-apply** — writes four configs back to S3 each week: `scoring_weights.json` (Research), `executor_params.json` (Executor 60-trial random search over 6 risk params, ranked by Sharpe), `predictor_params.json` (veto threshold auto-tune), `research_params.json` (deferred until 200+ samples)
- **Predictor synthetic backtest** — replays 10y of synthetic signals through the meta-ensemble on the full S3 price cache; primary param-sweep substrate
- **VectorBT portfolio simulation** — replays historical orders to produce Sharpe / drawdown / Calmar / alpha tracking
- **Component grading** — A–F scorecard across all system components rolled into a 52-week trend, used for the weekly evaluator email
- **LLM-as-judge eval** (consolidated 2026-04-24) — judge rubric scoring runs inside the same spot job as backtest + parity

The repository has no single top-level package: the source tree is `analysis/`, `optimizer/`, `store/`, `synthetic/`, `replay/`, `loaders/`, the `lambda_*` handlers, plus root-level modules such as `backtest.py`, `evaluate.py`, and `reporter.py`.

## Why it exists

This is the system's learning mechanism, and the Phase 2 measurement contribution. Every week the backtester captures whether the prior week's signals + parameter set produced expected outcomes, measures signal quality, runs parameter sweeps, and writes the optimized parameter set forward — closing the system's learning loop without manual intervention. The weekly cadence + auto-apply discipline is the substrate that lets Phase 3 systematically tune toward sustained alpha; without it, parameter changes would require manual deployment and the feedback loop would close in months instead of weeks.

### Architecture

```mermaid
flowchart LR
    History[Historical signals + trades<br/>research.db · trades.db · S3] --> Eval
    Synth[Synthetic 10y signal pipeline<br/>predictor meta-ensemble replay] --> Eval

    Eval[Signal quality eval<br/>regime · score-bucket · attribution]
    Eval --> Sweeps[Param sweeps<br/>weight + executor + veto + research]
    Sweeps --> Configs[(S3 config/*.json<br/>auto-applied weekly)]

    Eval --> Report[Markdown + CSV report<br/>weekly evaluator email]
    Eval --> Grades[A-F component grades<br/>52-week trend]
```

Runs weekly after Predictor Training on a c5.large EC2 spot instance (~$0.01/week). The spot instance now runs backtest + parity + evaluator + LLM-as-judge atomically — consolidated from 8 dedicated SF states into one job (2026-04-24).

## How to run it

Requires Python 3.11+ and the dependencies pinned for this repo (vectorbt, LightGBM, pandas).

```bash
# from the repo root
python -m venv .venv && source .venv/bin/activate
pip install -e .            # or: pip install -r requirements.txt

# weekly evaluator entry point (signal quality + grades + report)
python -m evaluate

# vectorbt portfolio simulation over historical orders
python backtest.py
```

Production runs are launched by the Step Function on the weekly schedule; `lambda_*` handlers are the Lambda-facing entry points. S3 credentials/buckets come from the environment configured for the account — no secrets live in this repo.

This repo is **public**. Optimizer guardrails, sweep bounds, and config-promotion thresholds live in the private [`alpha-engine-config`](https://github.com/nousergon/alpha-engine-config) repo. Architecture and approach are public; specific values are private.

## How to run the test suite

```bash
pytest tests/ -v --cov=. --cov-report=term-missing
```

CI measures the **entire repository source tree** with `--cov=.` — not a single submodule — so no source module can drift outside the measured scope. Coverage configuration lives in `pyproject.toml`:

- `[tool.coverage.run]` sets `source = ["."]` and omits only tests, the venv, and sibling repos checked out into the tree by CI (`.executor-src/*`, `.sf-defs/*`) for cross-repo parity tests — those are other repos' code, measured by their own suites.
- `[tool.coverage.report]` sets a **single enforced ratchet floor** of `fail_under = 74`, rounded down from measured coverage at introduction (74.65%) so the suite passes with headroom. It gates regression, it is not a target.

`tests/test_coverage_scope.py` pins all of the above: that CI's coverage target covers the whole tree, that exactly one enforcement floor exists and is at least 74, and that the omission list matches the justified entries above — so changing `--cov` to a submodule, adding an unmeasured source module, or quietly relaxing the floor fails the suite.

## Deeper documentation

- [`OVERVIEW.md`](OVERVIEW.md) — code index for this repository
- [`alpha-engine-docs`](https://github.com/nousergon/nousergon-docs) — system overview, Step Function orchestration, phase trajectory
- Sister repos:

| Module | Repo |
|---|---|
| Executor | [`alpha-engine`](https://github.com/nousergon/crucible-executor) |
| Data | [`alpha-engine-data`](https://github.com/nousergon/nousergon-data) |
| Research | [`alpha-engine-research`](https://github.com/nousergon/crucible-research) |
| Predictor | [`alpha-engine-predictor`](https://github.com/nousergon/crucible-predictor) |
| Dashboard | [`alpha-engine-dashboard`](https://github.com/nousergon/crucible-dashboard) |
| Library | [`alpha-engine-lib`](https://github.com/nousergon/nousergon-lib) |
| Docs | [`alpha-engine-docs`](https://github.com/nousergon/nousergon-docs) |

## License

AGPL-3.0-only — see [LICENSE](LICENSE). Commercial licenses available — contact brian@nousergon.ai.
