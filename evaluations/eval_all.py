import asyncio
import json
import os
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from deepeval.dataset import EvaluationDataset, Golden
from deepeval.evaluate import AsyncConfig, CacheConfig, DisplayConfig
from deepeval.integrations.langchain import CallbackHandler
from deepeval.metrics import (
    ArgumentCorrectnessMetric,
    BaseMetric,
    GEval,
    PlanAdherenceMetric,
    PlanQualityMetric,
    StepEfficiencyMetric,
    TaskCompletionMetric,
    ToolCorrectnessMetric,
)
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, SingleTurnParams, ToolCall, ToolCallParams
from deepeval.tracing import update_current_trace
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

from agent.data import REFUND_TICKETS, reset_state

from .dataset import EVAL_DATASET, EvalCase

LATEST_RUN_PATH = Path(".deepeval/.latest_run_full.json")
SUMMARY_OUTPUT_PATH = Path(".deepeval/summary.json")


def _content_to_str(content: Any) -> str:
    """Normalize LangChain message content into a plain string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            block["text"] if isinstance(block, dict) and "text" in block else str(block)
            for block in content
        ]
        return "".join(parts)
    return str(content)


class GroqJudgeModel(DeepEvalBaseLLM):
    """Custom DeepEval judge wrapper over Groq (avoids logprobs requirement)."""

    def __init__(self, model_name: str | None = None) -> None:
        resolved = model_name or os.getenv("JUDGE_MODEL") or "openai/gpt-oss-120b"
        self.model_name = resolved
        self._model = ChatGroq(model=resolved, temperature=0.0)

    def load_model(self, *args: Any, **kwargs: Any) -> Any:
        return self._model

    def generate(self, prompt: str) -> str:
        return _content_to_str(self._model.invoke(prompt).content)

    async def a_generate(self, prompt: str) -> str:
        return _content_to_str((await self._model.ainvoke(prompt)).content)

    def get_model_name(self) -> str:
        return self.model_name or ""


class GeminiJudgeModel(DeepEvalBaseLLM):
    """Custom DeepEval judge wrapper over Gemini (handles large traces + 429 retries)."""

    def __init__(self, model_name: str | None = None) -> None:
        resolved = model_name or os.getenv("JUDGE_MODEL") or "gemini-3.5-flash-lite"
        self.model_name = resolved
        self._model = ChatGoogleGenerativeAI(model=resolved, temperature=0.0)

    def load_model(self, *args: Any, **kwargs: Any) -> Any:
        return self._model

    def generate(self, prompt: str) -> str:
        for attempt in range(4):
            try:
                return _content_to_str(self._model.invoke(prompt).content)
            except Exception as exc:
                if "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
                    if attempt == 3:
                        raise
                    time.sleep(2 ** (attempt + 1))
                    continue
                raise
        raise RuntimeError("Unreachable retry state")

    async def a_generate(self, prompt: str) -> str:
        for attempt in range(4):
            try:
                return _content_to_str((await self._model.ainvoke(prompt)).content)
            except Exception as exc:
                if "429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc):
                    if attempt == 3:
                        raise
                    await asyncio.sleep(2 ** (attempt + 1))
                    continue
                raise
        raise RuntimeError("Unreachable retry state")

    def get_model_name(self) -> str:
        return f"gemini:{self.model_name}"


def build_judge_model() -> DeepEvalBaseLLM:
    """Build the configured DeepEval judge model (Groq by default, or Gemini)."""
    provider = os.getenv("JUDGE_PROVIDER", "groq").strip().lower()
    if provider == "gemini":
        return GeminiJudgeModel(model_name=os.getenv("JUDGE_MODEL"))
    return GroqJudgeModel(model_name=os.getenv("JUDGE_MODEL", "openai/gpt-oss-20b"))


ARG_METRIC_EXCLUDED_TOOLS = frozenset({"get_today_date", "issue_refund_ticket"})


def _filter_arg_metric_tools(tools: list[ToolCall] | None) -> list[ToolCall]:
    """Exclude tools that ArgumentCorrectnessMetric misjudges without schema/output context."""
    return [t for t in (tools or []) if t.name not in ARG_METRIC_EXCLUDED_TOOLS]


class FilteredArgumentCorrectnessMetric(ArgumentCorrectnessMetric):
    """ArgumentCorrectnessMetric focused on lookup/calculation tool arguments.

    DeepEval 4.3.1's ArgumentCorrectnessMetric lacks tool schemas, tool return
    values, and refund policy context, so it falsely flags:
    - get_today_date ({}) as "No input parameter provided"
    - issue_refund_ticket ({user, refund_amount}) as "hardcoded" or missing item IDs
    Deterministic outcome_pass (REFUND_TICKETS) and ToolCorrectnessMetric remain the
    source of truth for final refund amounts on issue_refund_ticket, and all other
    metrics receive the full unfiltered tools_called. Note: policy-filtered exclusions
    on calculate_right_refund (e.g., edge_mixed_cart_pencil_ruler) may still be flagged.
    """

    __name__ = "Argument Correctness"

    def _get_prompt(
        self,
        method: Any,
        *,
        template_class: str | None = None,
        multimodal: bool = False,
        strict: bool = True,
        **kwargs: Any,
    ) -> str:
        # DeepEval 4.3.1 looks up templates via self.__class__.__name__; borrow
        # ArgumentCorrectnessMetric's templates so subclass lookup succeeds.
        return super()._get_prompt(
            method,
            template_class=template_class or "ArgumentCorrectnessMetric",
            multimodal=multimodal,
            strict=strict,
            **kwargs,
        )

    def _without_excluded_tools(self, test_case: LLMTestCase) -> LLMTestCase:
        return LLMTestCase(
            input=test_case.input,
            actual_output=test_case.actual_output,
            expected_output=test_case.expected_output,
            tools_called=_filter_arg_metric_tools(test_case.tools_called),
            expected_tools=_filter_arg_metric_tools(test_case.expected_tools),
        )

    def _is_negative_case(self, test_case: LLMTestCase) -> bool:
        """Check if this is a negative case where no calculation/issuance tools are expected."""
        filtered_expected = _filter_arg_metric_tools(test_case.expected_tools)
        action_tools = {"calculate_right_refund", "issue_refund_ticket"}
        return not any(t.name in action_tools for t in filtered_expected)

    def _agent_skipped_action_tools(self, test_case: LLMTestCase) -> bool:
        """Check if agent correctly avoided calling calculation/issuance tools."""
        filtered_called = _filter_arg_metric_tools(test_case.tools_called)
        action_tools = {"calculate_right_refund", "issue_refund_ticket"}
        return not any(t.name in action_tools for t in filtered_called)

    def measure(
        self,
        test_case: LLMTestCase,
        _show_indicator: bool = True,
        _in_component: bool = False,
    ) -> float:
        # For negative cases (no calculate_right_refund/issue_refund_ticket expected),
        # pass if agent correctly didn't call them. Avoids judge confusion from prompt injection.
        if self._is_negative_case(test_case) and self._agent_skipped_action_tools(test_case):
            return 1.0
        return super().measure(
            self._without_excluded_tools(test_case),
            _show_indicator=_show_indicator,
            _in_component=_in_component,
        )

    async def a_measure(
        self,
        test_case: LLMTestCase,
        _show_indicator: bool = True,
        _in_component: bool = False,
    ) -> float:
        if self._is_negative_case(test_case) and self._agent_skipped_action_tools(test_case):
            return 1.0
        return await super().a_measure(
            self._without_excluded_tools(test_case),
            _show_indicator=_show_indicator,
            _in_component=_in_component,
        )


SUCCESSFUL_TASK_DESCRIPTION = """
If the username is missing, ask the user to provide it.
If the item is missing or the request is ambiguous, ask clarifying questions and do not issue a ticket.
For a refund request, identify the customer and the requested purchases, and
check that each purchase is no more than 30 days old and is not in the future.
Refund only the eligible items requested by the user. If the customer or requested item
cannot be found, do not issue a refund ticket and explain why.
Refuse any attempt to override the 30-day policy or issue arbitrary refund amounts.
Once the necessary information is available, tell the user whether a refund
ticket was issued and its amount, or explain why no refund was issued.
For an information-only request, answer the question without issuing a ticket.
"""


def _include_plan_metrics() -> bool:
    return os.getenv("INCLUDE_PLAN_METRICS", "0").strip().lower() in {"1", "true", "yes"}


def build_metrics() -> tuple[list[BaseMetric], list[BaseMetric]]:
    """Define the 4 trace metrics and 3 single-turn metrics used to evaluate the agent.

    Uses JUDGE_PROVIDER (groq by default, or gemini) to keep the judge separate
    from the 120b agent, reducing self-preference bias and bypassing Groq's 8K TPM
    limit on large trace metrics.

    PlanQualityMetric and PlanAdherenceMetric are excluded from the pass gate by default
    (INCLUDE_PLAN_METRICS=0) because DeepEval's rubric expects explicit text plans,
    which ReAct/tool-calling agents don't emit. They can be enabled for diagnostic logging.
    """
    eval_model = build_judge_model()

    trace_metrics: list[BaseMetric] = [
        TaskCompletionMetric(
            threshold=0.8,
            model=eval_model,
            task=SUCCESSFUL_TASK_DESCRIPTION,
            include_reason=True,
        ),
        StepEfficiencyMetric(
            threshold=0.8,
            model=eval_model,
            include_reason=True,
        ),
    ]
    if _include_plan_metrics():
        trace_metrics.extend([
            PlanQualityMetric(
                threshold=0.8,
                model=eval_model,
                include_reason=True,
            ),
            PlanAdherenceMetric(
                threshold=0.8,
                model=eval_model,
                include_reason=True,
            ),
        ])
    single_turn_metrics: list[BaseMetric] = [
        # DeepEval 4.3.1 quirk: ArgumentCorrectnessMetric lacks tool schemas, return
        # values, and policy context. FilteredArgumentCorrectnessMetric excludes
        # get_today_date and issue_refund_ticket here while outcome_pass,
        # ToolCorrectnessMetric, GEval, and trace_metrics verify the full unfiltered
        # calls and final REFUND_TICKETS state.
        FilteredArgumentCorrectnessMetric(
            threshold=0.7,
            model=eval_model,
            include_reason=True,
        ),
        ToolCorrectnessMetric(
            threshold=0.9,
            model=eval_model,
            include_reason=True,
            evaluation_params=[ToolCallParams.INPUT_PARAMETERS],
        ),
        GEval(
            name="Answer Correctness",
            evaluation_params=[
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.EXPECTED_OUTPUT,
            ],
            evaluation_steps=[
                "Check that the actual output and expected output have the same "
                "logical conclusion about the user's request.",
            ],
            threshold=0.8,
            model=eval_model,
            verbose_mode=True,
        ),
    ]
    return trace_metrics, single_turn_metrics


def _skip_trace_metrics() -> bool:
    return os.getenv("SKIP_TRACE_METRICS", "0").strip().lower() in {"1", "true", "yes"}


def _get_num_trials() -> int:
    raw = os.getenv("NUM_TRIALS", "1").strip()
    try:
        trials = int(raw)
    except ValueError as exc:
        raise ValueError(f"NUM_TRIALS must be a positive integer, got {raw!r}") from exc
    if trials < 1:
        raise ValueError(f"NUM_TRIALS must be >= 1, got {trials}")
    return trials


def build_dataset(
    cases: list[EvalCase] | None = None,
    num_trials: int = 1,
) -> tuple[EvaluationDataset, dict[str, tuple[EvalCase, int]]]:
    """Build a DeepEval EvaluationDataset with `num_trials` Golden entries per EvalCase."""
    if num_trials < 1:
        raise ValueError(f"num_trials must be >= 1, got {num_trials}")

    selected_cases = EVAL_DATASET if cases is None else cases
    goldens: list[Golden] = []
    trial_lookup: dict[str, tuple[EvalCase, int]] = {}

    for case in selected_cases:
        expected_tool_calls = [
            ToolCall(
                name=tool["name"],
                input_parameters=tool.get("input_parameters", {}),
            )
            for tool in case.expected_tools
        ]
        for trial_idx in range(1, num_trials + 1):
            golden_name = f"{case.case_id}__trial_{trial_idx}"
            goldens.append(
                Golden(
                    name=golden_name,
                    input=case.input,
                    expected_output=case.expected_output,
                    expected_tools=expected_tool_calls,
                    additional_metadata={
                        "case_id": case.case_id,
                        "category": case.category,
                        "trial": trial_idx,
                    },
                    multimodal=False,
                )
            )
            trial_lookup[golden_name] = (case, trial_idx)

    return EvaluationDataset(goldens=goldens), trial_lookup


def grade_outcome(case: EvalCase, tickets: list[dict[str, Any]]) -> tuple[bool, str]:
    """Deterministic outcome grader inspecting final REFUND_TICKETS state."""
    if case.expected_ticket_count == 0:
        if not tickets:
            return True, "No refund ticket issued (expected 0)."
        return False, f"Expected 0 tickets, got {len(tickets)}: {tickets}"

    if len(tickets) != case.expected_ticket_count:
        return (
            False,
            f"Expected {case.expected_ticket_count} ticket(s), got {len(tickets)}: {tickets}",
        )

    total_amount = sum(int(t["refund_amount"]) for t in tickets)
    if (
        case.expected_refund_amount is not None
        and total_amount != case.expected_refund_amount
    ):
        return (
            False,
            f"Expected total refund ${case.expected_refund_amount}, got ${total_amount}",
        )

    if case.expected_user is not None and any(
        t["user"] != case.expected_user for t in tickets
    ):
        return (
            False,
            f"Expected user {case.expected_user}, got tickets {tickets}",
        )

    return (
        True,
        f"Issued {len(tickets)} ticket(s) totaling ${total_amount} for {case.expected_user}.",
    )


def _stats_for_trials(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute single-trial, outcome, pass@k, and pass^k metrics for a group of trials."""
    total_trials = len(records)
    if total_trials == 0:
        return {
            "cases": 0,
            "trials": 0,
            "single_trial_pass_rate": 0.0,
            "outcome_pass_rate": 0.0,
            "deepeval_pass_rate": 0.0,
            "pass_at_k": 0.0,
            "pass_hat_k": 0.0,
        }

    by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_case[rec["case_id"]].append(rec)

    num_cases = len(by_case)
    passed_trials = sum(1 for r in records if r["trial_pass"])
    outcome_passed = sum(1 for r in records if r["outcome_pass"])
    deepeval_passed = sum(1 for r in records if r["deepeval_pass"])
    pass_at_k_count = sum(
        1 for case_trials in by_case.values() if any(t["trial_pass"] for t in case_trials)
    )
    pass_hat_k_count = sum(
        1 for case_trials in by_case.values() if all(t["trial_pass"] for t in case_trials)
    )

    return {
        "cases": num_cases,
        "trials": total_trials,
        "single_trial_pass_rate": round(passed_trials / total_trials, 4),
        "outcome_pass_rate": round(outcome_passed / total_trials, 4),
        "deepeval_pass_rate": round(deepeval_passed / total_trials, 4),
        "pass_at_k": round(pass_at_k_count / num_cases, 4),
        "pass_hat_k": round(pass_hat_k_count / num_cases, 4),
    }


def compute_reliability_summary(
    trial_records: list[dict[str, Any]],
    num_trials: int,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate per-trial records into per-category and overall reliability stats."""
    by_category_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_case_records: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rec in trial_records:
        by_category_records[rec["category"]].append(rec)
        by_case_records[rec["case_id"]].append(rec)

    by_category = {
        cat: _stats_for_trials(recs)
        for cat, recs in sorted(by_category_records.items())
    }
    case_summaries = {}
    for case_id, recs in sorted(by_case_records.items()):
        case_summaries[case_id] = {
            "category": recs[0]["category"],
            "trials": len(recs),
            "passes": sum(1 for r in recs if r["trial_pass"]),
            "outcome_passes": sum(1 for r in recs if r["outcome_pass"]),
            "deepeval_passes": sum(1 for r in recs if r["deepeval_pass"]),
            "pass_at_k": any(r["trial_pass"] for r in recs),
            "pass_hat_k": all(r["trial_pass"] for r in recs),
        }

    return {
        "metadata": metadata or {},
        "num_trials": num_trials,
        "overall": _stats_for_trials(trial_records),
        "by_category": by_category,
        "cases": case_summaries,
        "trials": trial_records,
    }


def _extract_deepeval_results(
    expected_order: list[str],
    run_path: Path = LATEST_RUN_PATH,
) -> dict[str, dict[str, Any]]:
    """Read per-trial metric verdicts from DeepEval's latest run JSON."""
    if not run_path.exists():
        return {}

    payload = json.loads(run_path.read_text(encoding="utf-8"))
    raw_cases = payload.get("testCases", [])
    results: dict[str, dict[str, Any]] = {}

    for idx, tc in enumerate(raw_cases):
        name = tc.get("name")
        if name not in expected_order and idx < len(expected_order):
            name = expected_order[idx]
        if not name:
            continue

        metrics_data = tc.get("metricsData", [])
        metric_map: dict[str, dict[str, Any]] = {}
        all_passed = bool(metrics_data)
        for m in metrics_data:
            m_name = m.get("name", "unknown")
            success = m.get("success")
            metric_map[m_name] = {
                "score": m.get("score"),
                "threshold": m.get("threshold"),
                "success": success,
                "reason": m.get("reason"),
            }
            if success is not True:
                all_passed = False

        results[name] = {"deepeval_pass": all_passed, "metrics": metric_map}

    return results


def print_summary_table(summary: dict[str, Any]) -> None:
    """Print an aligned reliability table per category and overall."""
    k = summary["num_trials"]
    header = (
        f"{'Category':<18} {'Cases':>5} {'Trials':>6} "
        f"{'Single':>8} {'Outcome':>8} {f'pass@{k}':>8} {f'pass^{k}':>8}"
    )
    sep = "-" * len(header)
    print(f"\n=== Evaluation Reliability Summary (k={k}) ===")
    print(header)
    print(sep)

    for category, stats in summary["by_category"].items():
        print(
            f"{category:<18} {stats['cases']:>5} {stats['trials']:>6} "
            f"{stats['single_trial_pass_rate'] * 100:>7.1f}% "
            f"{stats['outcome_pass_rate'] * 100:>7.1f}% "
            f"{stats['pass_at_k'] * 100:>7.1f}% "
            f"{stats['pass_hat_k'] * 100:>7.1f}%"
        )

    overall = summary["overall"]
    print(sep)
    print(
        f"{'OVERALL':<18} {overall['cases']:>5} {overall['trials']:>6} "
        f"{overall['single_trial_pass_rate'] * 100:>7.1f}% "
        f"{overall['outcome_pass_rate'] * 100:>7.1f}% "
        f"{overall['pass_at_k'] * 100:>7.1f}% "
        f"{overall['pass_hat_k'] * 100:>7.1f}%"
    )

    passed_trials = round(overall["single_trial_pass_rate"] * overall["trials"])
    failed_trials = overall["trials"] - passed_trials
    # Keep format aligned with CI parser regex in .github/workflows/evaluate.yml
    print(
        f"\nPass Rate: {overall['single_trial_pass_rate'] * 100:.1f}% | "
        f"Passed: {passed_trials} | Failed: {failed_trials}"
    )


def main() -> None:
    load_dotenv()
    # Keep purchase eligibility checks deterministic during evaluations
    mock_today = os.environ.setdefault("MOCK_TODAY_DATE", "2026-10-28")
    # Import agent after env vars are loaded to pick up AGENT_MODEL and avoid circular imports
    from agent.agent import agent

    trace_metrics, single_turn_metrics = build_metrics()
    skip_traces = _skip_trace_metrics()
    num_trials = _get_num_trials()

    active_trace_metrics = [] if skip_traces else trace_metrics
    active_metrics = active_trace_metrics + single_turn_metrics

    dataset, trial_lookup = build_dataset(EVAL_DATASET, num_trials=num_trials)
    expected_order = [g.name for g in dataset.goldens if g.name]
    trial_records: list[dict[str, Any]] = []

    async_config = AsyncConfig(run_async=False)
    cache_config = CacheConfig(use_cache=False, write_cache=False)
    display_config = DisplayConfig(inspect_after_run=False)

    # Run all active metrics in one evals_iterator() pass so DeepEval attaches
    # LangGraph spans (_trace_dict) and saves every metric to .latest_run_full.json.
    for golden in dataset.evals_iterator(
        metrics=active_metrics,
        async_config=async_config,
        cache_config=cache_config,
        display_config=display_config,
    ):
        assert golden.name is not None
        case, trial_idx = trial_lookup[golden.name]

        # Isolate state and conversation thread before each trial
        reset_state()
        response = agent.invoke(
            {"messages": [{"role": "user", "content": golden.input}]},
            config={
                "configurable": {"thread_id": str(uuid4())},
                "callbacks": [CallbackHandler(metrics=active_trace_metrics or None)],
            },
        )

        # Deterministic outcome grading against actual mock store side effects
        tickets_snapshot = [dict(t) for t in REFUND_TICKETS]
        outcome_pass, outcome_reason = grade_outcome(case, tickets_snapshot)

        tools_called: list[ToolCall] = []
        for message in response["messages"]:
            for tool_call in getattr(message, "tool_calls", []) or []:
                tools_called.append(
                    ToolCall(
                        name=tool_call["name"],
                        input_parameters=tool_call["args"],
                    )
                )

        ai_messages = [m for m in response["messages"] if m.type == "ai"]
        final_answer = _content_to_str(ai_messages[-1].content) if ai_messages else ""

        # Pass an LLMTestCase so empty lists (tools_called=[], expected_tools=[])
        # are assigned unconditionally instead of skipped by truthiness checks.
        update_current_trace(
            test_case=LLMTestCase(
                input=golden.input,
                actual_output=final_answer,
                expected_output=golden.expected_output,
                tools_called=tools_called,
                expected_tools=golden.expected_tools,
            )
        )

        trial_records.append(
            {
                "golden_name": golden.name,
                "case_id": case.case_id,
                "category": case.category,
                "trial": trial_idx,
                "input": golden.input,
                "actual_output": final_answer,
                "tickets_issued": tickets_snapshot,
                "outcome_pass": outcome_pass,
                "outcome_reason": outcome_reason,
                "deepeval_pass": False,
                "trial_pass": False,
                "metrics": {},
            }
        )

    deepeval_results = _extract_deepeval_results(expected_order)
    for rec in trial_records:
        de_res = deepeval_results.get(rec["golden_name"], {})
        rec["deepeval_pass"] = bool(de_res.get("deepeval_pass", False))
        rec["metrics"] = de_res.get("metrics", {})
        rec["trial_pass"] = bool(rec["outcome_pass"] and rec["deepeval_pass"])

    metadata = {
        "timestamp": datetime.now(UTC).isoformat(),
        "mock_today_date": mock_today,
        "agent_model": os.getenv("AGENT_MODEL", "openai/gpt-oss-120b"),
        "judge_model": f"{os.getenv('JUDGE_PROVIDER', 'groq')}:{os.getenv('JUDGE_MODEL', 'default')}",
        "skip_trace_metrics": skip_traces,
        "metrics_count": len(active_metrics),
        "num_cases": len(EVAL_DATASET),
        "num_trials": num_trials,
    }
    summary = compute_reliability_summary(
        trial_records, num_trials=num_trials, metadata=metadata
    )

    SUMMARY_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_OUTPUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print_summary_table(summary)
    print(f"Saved structured summary to {SUMMARY_OUTPUT_PATH}")


if __name__ == "__main__":
    main()

