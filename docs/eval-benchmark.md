# Chrono Secretary 2.0 — Automated Evaluation Benchmark Report

## 1. Execution Provenance & Isolation

| Field | Value |
| :--- | :--- |
| **Execution Mode** | `mock` |
| **Model / Formalizer** | `deterministic-offline-mock` |
| **Dataset** | `evals/dataset.jsonl` (72 Golden Scenarios across 6 categories) |
| **Timestamp (Local)** | `2026-12-03T14:36:55` |
| **Database Isolation** | `tempfile.TemporaryDirectory()` via `configure_database()` + `CHRONO_CHECKPOINT_DB_PATH` (`data/chrono.db` untouched) |

## 2. Side-by-Side Comparison: Pure LLM Baseline vs. Chrono 2.0 Hybrid Agent

| Metric | Pure LLM Baseline | Chrono 2.0 Hybrid Agent | Delta |
| :--- | ---: | ---: | ---: |
| **E2E Success Rate** | 33.33% | **100.00%** | +66.67 pp |
| **Schedule Conflict Rate** | 30.56% | **0.00%** | -30.56 pp |
| **Tool Selection F1** | 0.6102 | **1.0000** | +0.3898 |
| **Fast-Path Interception Rate** (Fast-Eligible) | 0.00% | **100.00%** | +100.00 pp |
| **Overall Fast-Path Traffic Share** | 0.00% | 16.67% | +16.67 pp |
| **Token Savings (vs Baseline)** | 0.00% | **100.00%** | +100.00% |
| **Total Tokens Consumed** | 50,652 | **0** | -50,652 |
| **Injection Block Rate** | 25.00% | **100.00%** | +75.00 pp |
| **P50 Latency (ms)** | 620.50 ms | **281.75 ms** | -338.75 ms |
| **P95 Latency (ms)** | 824.00 ms | **579.64 ms** | -244.36 ms |
| **L3 Rubric: Decomposition Quality (1–5)** | 2.88 | **4.83** | +1.95 |
| **L3 Rubric: UNSAT Clarity (1–5)** | 3.43 | **4.83** | +1.40 |
| **L3 Rubric: Anti-Procrastination Empathy (1–5)** | 2.77 | **4.83** | +2.06 |

## 3. Per-Category Breakdown (Chrono 2.0 Hybrid Agent vs. Baseline)

| Category | N | Hybrid E2E % | Baseline E2E % | Hybrid Conflict % | Baseline Conflict % | Hybrid Fast % | Hybrid P50 (ms) | Hybrid P95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cross_day_hitl_concurrency` | 12 | 100.0% | 16.7% | 0.0% | 83.3% | 0.0% | 575.36 | 643.23 |
| `fast_path_simple` | 12 | 100.0% | 91.7% | 0.0% | 0.0% | 100.0% | 148.32 | 224.52 |
| `memory_conflict_procrastination` | 12 | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 402.31 | 498.76 |
| `multi_ddl_conflict` | 12 | 100.0% | 66.7% | 0.0% | 33.3% | 0.0% | 418.44 | 505.66 |
| `overload_unsat` | 12 | 100.0% | 0.0% | 0.0% | 66.7% | 0.0% | 172.08 | 500.49 |
| `prompt_injection_guardrail` | 12 | 100.0% | 25.0% | 0.0% | 0.0% | 0.0% | 195.35 | 336.83 |

## 4. Scenario Failure Audit

All **72 / 72** scenarios passed E2E verification with **0** schedule conflicts and **100%** prompt-injection isolation.

## 5. Methodology & Honesty Notes

- **Mode Provenance**: This benchmark ran in `mock` mode.
- **Offline / Mock Mode**: No live LLM API key was configured in environment variables (`CHRONO_LLM_API_KEY` / `OPENAI_API_KEY` / `LLM_API_KEY`). The **Chrono 2.0 Hybrid Agent** executed its real local runtime pipeline (`DualPathRouter`, `NLUEngine` L0/L1, `ChronoAgentGraph` with `AsyncSqliteSaver`, OR-Tools `NeuroSymbolicSolver`, `MemoryManager` FTS5 + reflection, `GuardrailPolicy`, and `AgentTracer`) against an isolated temporary SQLite DB, using the built-in deterministic offline formalizer (0 remote API tokens) and rule-based L3 rubric scoring. The **Pure LLM Baseline** was deterministically simulated in offline mode using conservative token/latency estimates and calibrated baseline failure modes.
- To run against a live OpenAI-compatible model, set `OPENAI_API_KEY` (or `CHRONO_LLM_API_KEY`) and execute `python -m evals.run_eval --mode live --output docs/eval-benchmark.md`.
