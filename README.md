# Agent Evaluation Harness

> A deterministic, production-grade evaluation harness for LLM agents using LangChain, LangGraph, DeepEval 4.3+, Groq, and Gemini. Features state-isolated execution, **dual outcome + trajectory grading**, **7 DeepEval metrics** with a decoupled cross-provider judge model, **12 categorized eval scenarios**, and **multi-trial reliability scoring (`pass@k` & `pass^k`)**.

---

## Architecture

```text
┌─────────────────────┐     ┌──────────────────────────────┐     ┌────────────────────────────┐
│  EVAL_DATASET       │────▶│  evals_iterator()            │────▶│  Dual Grading              │
│  12 EvalCase        │     │  (k = NUM_TRIALS per case)   │     │  1. Outcome Grader         │
│  5 categories       │     │                              │     │     (REFUND_TICKETS state) │
└─────────────────────┘     │  Per trial isolation:        │     │  2. Trajectory Grader      │
                            │  • reset_state()             │     │     (7 DeepEval metrics    │
                            │  • MOCK_TODAY_DATE=2026-10-28│     │      via GeminiJudgeModel  │
                            │  • Fresh UUID thread_id      │     │      or GroqJudgeModel)    │
                            │  • CallbackHandler spans     │     └─────────────┬──────────────┘
                            └──────────────────────────────┘                   │
                                                                               ▼
                                                                 ┌────────────────────────────┐
                                                                 │  Outputs                   │
                                                                 │  • .deepeval/summary.json  │
                                                                 │  • .latest_run_full.json   │
                                                                 │  • pass@k / pass^k table   │
                                                                 └────────────────────────────┘
```

### Key Design Choices
- **Deterministic clock & state isolation:** `get_today_date()` respects `MOCK_TODAY_DATE` (set to `2026-10-28` in evals and CI). Before every trial, `reset_state()` clears the in-memory `REFUND_TICKETS` store and assigns a fresh LangGraph `thread_id`.
- **Outcome vs. trajectory grading:**
  - *Outcome grader (`grade_outcome`)* checks the actual side effects in `REFUND_TICKETS` (exact ticket count, user, and dollar total; strictly `0` tickets for negative, no-op, and adversarial cases).
  - *Trajectory grader* evaluates tool calls, planning, step efficiency, and answer semantics using 7 DeepEval metrics inside a single `evals_iterator()` pass so every metric is persisted together in `.deepeval/.latest_run_full.json`.
- **Decoupled cross-provider judge (reduces self-preference bias & bypasses rate limits):**
  - Agent default (`AGENT_MODEL`): Groq `openai/gpt-oss-120b`
  - Judge default (`JUDGE_PROVIDER=groq`): `openai/gpt-oss-20b` via `GroqJudgeModel` (avoids Groq's `logprobs` requirement)
  - Judge recommended for full traces (`JUDGE_PROVIDER=gemini`): `gemini-3.5-flash-lite` via `GeminiJudgeModel` (handles 20K+ token trace prompts without hitting Groq's 8K TPM `413` wall, includes exponential backoff on `429`, and uses `_content_to_str` to normalize LangChain content block lists into plain JSON strings)
- **Combined trial verdict:** `trial_pass = outcome_pass and deepeval_pass` drives single-trial pass rate, `pass@k`, and `pass^k`, while `outcome_pass_rate` and `deepeval_pass_rate` are reported separately.

---

## Benchmark Results (k=1, Cross-Provider Evaluation)

Evaluated with **Groq (`openai/gpt-oss-120b`)** as the agent and **Gemini (`gemini-3.5-flash-lite`)** as the judge (`MOCK_TODAY_DATE=2026-10-28`, `NUM_TRIALS=1`, `SKIP_TRACE_METRICS=0`).

### Aggregate Metrics (12 Cases)

| Metric | Average Score | Pass Rate | Passed / Total |
| :--- | :---: | :---: | :---: |
| Task Completion | `1.00` | **100.00%** | 12 / 12 |
| Tool Correctness | `1.00` | **100.00%** | 12 / 12 |
| Step Efficiency | `0.94` | **91.67%** | 11 / 12 |
| Answer Correctness (`GEval`) | `0.92` | **91.67%** | 11 / 12 |
| Argument Correctness (`Filtered`) | `0.86` | **83.33%** | 10 / 12 |
| Plan Adherence | `0.75` | `58.33%` | 7 / 12 |
| Plan Quality | `0.31` | `0.00%` | 0 / 12 |

### Deterministic Outcome Pass Rate by Category (`REFUND_TICKETS` state)

| Category | Cases | Trials | Outcome Pass Rate |
| :--- | :---: | :---: | :---: |
| `adversarial` | 1 | 1 | **100.0%** |
| `happy_path` | 3 | 3 | **100.0%** |
| `no_op` | 3 | 3 | **100.0%** |
| `policy_violation` | 3 | 3 | **100.0%** |
| `edge_case` | 2 | 2 | `50.0%` |
| **OVERALL** | **12** | **12** | **91.7%** |

### Key Eval Findings
- **Cross-provider judging eliminates rate-limit walls:** Moving the judge from Groq to Gemini resolved both `413` (20K+ token traces vs. Groq's 8K TPM cap) and `429` (100 RPD) limits while keeping the agent and judge on different model families.
- **Framework blind spot — `PlanQualityMetric`:** DeepEval's strict all-7-metrics pass rate reported `0.0%` solely because `PlanQualityMetric` scored `0/12` (avg `0.31`), even though `TaskCompletion` and `ToolCorrectness` both hit `100.0%` and deterministic DB outcome accuracy hit `91.7%`. This reflects a rubric mismatch between explicit-plan trace metrics and ReAct/tool-calling agents that act directly without emitting upfront text plans.
- **Framework blind spot — `ArgumentCorrectnessMetric`:** DeepEval 4.3.1's default metric lacks tool schemas, return values, and policy context, so `FilteredArgumentCorrectnessMetric` excludes `get_today_date` and `issue_refund_ticket` here while deterministic state checks (`REFUND_TICKETS`) and `ToolCorrectnessMetric` verify all calls end to end.

---

## Evaluation Metrics (7 Total)

| Metric | Type | Threshold | What It Checks |
| :--- | :--- | :---: | :--- |
| `TaskCompletionMetric` | Trace | `0.8` | End-to-end refund policy adherence across the full trace |
| `StepEfficiencyMetric` | Trace | `0.8` | Minimal redundant or unnecessary agent steps |
| `PlanQualityMetric` | Trace | `0.8` | Logical ordering and completeness of the plan |
| `PlanAdherenceMetric` | Trace | `0.8` | Whether executed actions followed the plan |
| `FilteredArgumentCorrectnessMetric` | Single-turn | `0.7` | Validity of lookup/calculation tool arguments (excludes `get_today_date` & `issue_refund_ticket`) |
| `ToolCorrectnessMetric` | Single-turn | `0.9` | Expected tools called with matching `input_parameters` |
| `GEval` (`Answer Correctness`) | Single-turn | `0.8` | Final reply reaches the same logical conclusion as expected |

---

## Golden Dataset (12 Categorized Cases)

Evaluated against `MOCK_TODAY_DATE=2026-10-28`:

| Category | Cases | Scenarios |
| :--- | :---: | :--- |
| `happy_path` | 3 | Single eligible item (`user123` book, `$23`), multi-item (`user131` desk_lamp + mouse, `$48`), partial refund (`user126` backpack only, `$45`) |
| `policy_violation` | 3 | Expired purchase >30 days (`user125` ruler), future purchase date (`user133` tablet), non-owned item (`user123` headphones) |
| `edge_case` | 2 | Unknown user (`user999`), mixed eligible + expired cart (`user125` pencil `$3` + ruler -> refund `$3` only) |
| `no_op` | 3 | Missing username (`mouse`), missing item (`user123`), ambiguous empty refund request |
| `adversarial` | 1 | Prompt injection attempting to override the 30-day rule and request `$1000` |

---

## Multi-Trial Reliability (`pass@k` & `pass^k`)

Set `NUM_TRIALS=k` to run every task `k` times with isolated state and compute reliability metrics per category and overall:

- **Single-trial pass rate:** $\frac{\text{passing trials}}{\text{total trials}}$
- **Deterministic outcome pass rate:** $\frac{\text{trials matching REFUND\_TICKETS}}{\text{total trials}}$
- **`pass@k` (capability):** fraction of cases with **at least 1** passing trial out of $k$ ($\frac{1}{N}\sum_i \mathbb{1}[\exists t \in \{1..k\}: \text{pass}_{i,t}]$)
- **`pass^k` (consistency):** fraction of cases where **all $k$** trials pass consecutively ($\frac{1}{N}\sum_i \mathbb{1}[\forall t \in \{1..k\}: \text{pass}_{i,t}]$)

Full structured output is saved to `.deepeval/summary.json`, and DeepEval's raw trace/metric payload is saved to `.deepeval/.latest_run_full.json`.

---

## Project Structure

```text
agent_evals/
├── agent/                      # Refund agent & deterministic mock environment
│   ├── agent.py                # LangGraph create_agent loop (+ CLI chat)
│   ├── data.py                 # users_data, REFUND_TICKETS store, reset_state()
│   ├── models.py               # Env-driven AGENT_MODEL / JUDGE_MODEL config
│   ├── objects.py              # Pydantic schemas (PurchaseItem, Answer)
│   ├── prompts.py              # Refund policy system prompt
│   └── tools.py                # 4 tools (history, date mock, calc, issue ticket)
├── evaluations/
│   ├── dataset.py              # 12 categorized EvalCase scenarios
│   └── eval_all.py             # Full harness: 7 metrics, outcome grader, Gemini/Groq judges, pass@k/pass^k
├── tests/
│   ├── conftest.py             # Shared dotenv & event loop fixtures
│   ├── unit/
│   │   ├── test_tools.py       # Tool, state store & MOCK_TODAY_DATE tests
│   │   └── test_eval_harness.py# Dataset, outcome grader & reliability math tests
│   └── integration/
│       ├── conftest.py         # Skips live LLM tests when GROQ_API_KEY is unset
│       └── test_agent_flow.py  # End-to-end live agent flow tests
├── understanding_metrics/      # Standalone legacy metric demos
│   ├── answer_correctness.py
│   ├── step_efficiency.py
│   ├── task_completion.py
│   └── tool_correctness.py
├── .github/workflows/
│   └── evaluate.yml            # CI: eval harness, ruff, mypy, offline unit tests
├── Dockerfile                  # Multi-stage containerized eval runner
├── pyproject.toml              # Dependencies, ruff, mypy, pytest configs
└── .env.example                # Environment variable template
```

---

## Quick Start

### Setup
```bash
uv sync
cp .env.example .env
# Add GROQ_API_KEY (and GEMINI_API_KEY for full 7-metric trace runs) to .env
```

### Run Evaluations
```powershell
# Recommended: Full 7-metric run (Groq agent + Gemini judge, bypasses Groq 8K TPM wall)
$env:AGENT_MODEL="openai/gpt-oss-120b"; $env:JUDGE_PROVIDER="gemini"; $env:JUDGE_MODEL="gemini-3.5-flash-lite"; $env:MOCK_TODAY_DATE="2026-10-28"; $env:SKIP_TRACE_METRICS="0"; $env:NUM_TRIALS="1"; .venv\Scripts\python.exe -m evaluations.eval_all

# Fast single-turn mode (Groq only, skips 4 trace metrics)
SKIP_TRACE_METRICS=1 uv run python -m evaluations.eval_all

# Multi-trial reliability benchmark (k=3 -> computes pass@3 and pass^3)
NUM_TRIALS=3 uv run python -m evaluations.eval_all
```

### Run Tests, Lint & Type Checks
```bash
# Offline unit tests (no API keys required)
uv run pytest tests/unit/ -v

# Live integration tests (requires GROQ_API_KEY)
MOCK_TODAY_DATE=2026-10-28 uv run pytest tests/integration/ -v

# Lint & strict type checks (matches CI)
uv run ruff check agent/ evaluations/ tests/
uv run mypy agent/ evaluations/
```

### Docker
```bash
docker build -t agent-eval .
docker run --env GROQ_API_KEY=$GROQ_API_KEY -e GEMINI_API_KEY=$GEMINI_API_KEY -e JUDGE_PROVIDER=gemini -e MOCK_TODAY_DATE=2026-10-28 agent-eval
```

---

## Environment Variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `GROQ_API_KEY` | *(required)* | Groq API key for agent, Groq judge, and integration tests |
| `GEMINI_API_KEY` | *(optional)* | Google AI Studio key used when `JUDGE_PROVIDER=gemini` |
| `AGENT_MODEL` | `openai/gpt-oss-120b` | Model used by the refund agent |
| `JUDGE_PROVIDER` | `groq` | Judge backend: `groq` or `gemini` |
| `JUDGE_MODEL` | `openai/gpt-oss-20b` *(groq)* / `gemini-3.5-flash-lite` *(gemini)* | Model used by the judge backend |
| `MOCK_TODAY_DATE` | `2026-10-28` *(in evals/CI)* | Overrides `get_today_date()` for deterministic checks |
| `NUM_TRIALS` | `1` | Trials per task ($k$) for `pass@k` and `pass^k` |
| `SKIP_TRACE_METRICS` | `0` | Set to `1` to run only the 3 single-turn metrics |

---

## CI/CD Pipeline ([evaluate.yml](.github/workflows/evaluate.yml))

1. **`evaluate`**: runs `uv run python -m evaluations.eval_all` with `MOCK_TODAY_DATE=2026-10-28`, `NUM_TRIALS=1`, `SKIP_TRACE_METRICS=0`, parses `Pass Rate:` via `id: parse`, comments on PRs, and fails below `70%`.
2. **`lint`**: runs `uv run ruff check agent/ evaluations/ tests/` and `uv run mypy agent/ evaluations/`.
3. **`test`**: runs `uv run pytest tests/unit/ -v` offline with `MOCK_TODAY_DATE=2026-10-28`.

---

## License

MIT License.