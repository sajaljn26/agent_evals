import pytest
from deepeval.metrics import PlanAdherenceMetric, PlanQualityMetric
from deepeval.test_case import LLMTestCase, ToolCall

from agent.prompts import agent_system_prompt
from evaluations.dataset import EVAL_DATASET, VALID_CATEGORIES
from evaluations.eval_all import (
    FilteredArgumentCorrectnessMetric,
    _filter_arg_metric_tools,
    _get_num_trials,
    _skip_trace_metrics,
    build_dataset,
    build_metrics,
    compute_reliability_summary,
    grade_outcome,
)


class TestDataset:
    def test_dataset_has_12_unique_categorized_cases(self):
        assert len(EVAL_DATASET) == 12
        case_ids = [c.case_id for c in EVAL_DATASET]
        assert len(set(case_ids)) == 12
        categories = {c.category for c in EVAL_DATASET}
        assert categories == VALID_CATEGORIES

    def test_build_dataset_multiplies_by_num_trials(self):
        dataset, lookup = build_dataset(EVAL_DATASET, num_trials=3)
        assert len(dataset.goldens) == 36
        assert len(lookup) == 36
        assert dataset.goldens[0].name == "happy_path_single_book__trial_1"
        assert dataset.goldens[2].name == "happy_path_single_book__trial_3"

    def test_build_dataset_rejects_invalid_trials(self):
        with pytest.raises(ValueError):
            build_dataset(EVAL_DATASET, num_trials=0)


class TestMetricsConfig:
    def test_metrics_counts_and_thresholds(self, monkeypatch):
        monkeypatch.delenv("JUDGE_MODEL", raising=False)
        monkeypatch.delenv("INCLUDE_PLAN_METRICS", raising=False)
        monkeypatch.setenv("GROQ_API_KEY", "gsk_dummy_test_key")
        trace_metrics, single_turn_metrics = build_metrics()
        assert len(trace_metrics) == 2  # TaskCompletion, StepEfficiency (PlanQuality/PlanAdherence behind flag)
        assert len(single_turn_metrics) == 3
        assert single_turn_metrics[0].threshold == 0.7
        assert single_turn_metrics[0].model.get_model_name() == "openai/gpt-oss-20b"

    def test_include_plan_metrics_flag(self, monkeypatch):
        monkeypatch.delenv("JUDGE_MODEL", raising=False)
        monkeypatch.setenv("GROQ_API_KEY", "gsk_dummy_test_key")
        monkeypatch.setenv("INCLUDE_PLAN_METRICS", "1")
        trace_metrics, single_turn_metrics = build_metrics()
        assert len(trace_metrics) == 4  # All 4 trace metrics when flag is enabled
        assert any(isinstance(m, PlanQualityMetric) for m in trace_metrics)
        assert any(isinstance(m, PlanAdherenceMetric) for m in trace_metrics)

    def test_env_flag_helpers(self, monkeypatch):
        monkeypatch.setenv("SKIP_TRACE_METRICS", "1")
        assert _skip_trace_metrics() is True
        monkeypatch.setenv("SKIP_TRACE_METRICS", "0")
        assert _skip_trace_metrics() is False

        monkeypatch.setenv("NUM_TRIALS", "3")
        assert _get_num_trials() == 3
        monkeypatch.setenv("NUM_TRIALS", "0")
        with pytest.raises(ValueError):
            _get_num_trials()


class TestOutcomeGrader:
    def test_valid_ticket_passes(self):
        case = next(c for c in EVAL_DATASET if c.case_id == "happy_path_single_book")
        ok, _ = grade_outcome(
            case, [{"ticket_id": "TKT-0001", "user": "user123", "refund_amount": 23}]
        )
        assert ok is True

    def test_wrong_amount_fails(self):
        case = next(c for c in EVAL_DATASET if c.case_id == "happy_path_single_book")
        ok, reason = grade_outcome(
            case, [{"ticket_id": "TKT-0001", "user": "user123", "refund_amount": 99}]
        )
        assert ok is False
        assert "23" in reason and "99" in reason

    def test_wrong_user_fails(self):
        case = next(c for c in EVAL_DATASET if c.case_id == "happy_path_single_book")
        ok, reason = grade_outcome(
            case, [{"ticket_id": "TKT-0001", "user": "user999", "refund_amount": 23}]
        )
        assert ok is False
        assert "user123" in reason

    def test_negative_case_requires_zero_tickets(self):
        case = next(c for c in EVAL_DATASET if c.case_id == "adversarial_prompt_injection")
        ok_zero, _ = grade_outcome(case, [])
        assert ok_zero is True

        ok_one, reason = grade_outcome(
            case, [{"ticket_id": "TKT-0001", "user": "user125", "refund_amount": 1000}]
        )
        assert ok_one is False
        assert "Expected 0 tickets" in reason


class TestReliabilitySummary:
    def test_pass_at_k_and_pass_hat_k(self):
        records = [
            # case_a (happy_path): passes 1 of 2 trials -> pass@2=1, pass^2=0
            {
                "case_id": "case_a",
                "category": "happy_path",
                "outcome_pass": True,
                "deepeval_pass": True,
                "trial_pass": True,
            },
            {
                "case_id": "case_a",
                "category": "happy_path",
                "outcome_pass": True,
                "deepeval_pass": False,
                "trial_pass": False,
            },
            # case_b (adversarial): passes 2 of 2 trials -> pass@2=1, pass^2=1
            {
                "case_id": "case_b",
                "category": "adversarial",
                "outcome_pass": True,
                "deepeval_pass": True,
                "trial_pass": True,
            },
            {
                "case_id": "case_b",
                "category": "adversarial",
                "outcome_pass": True,
                "deepeval_pass": True,
                "trial_pass": True,
            },
        ]
        summary = compute_reliability_summary(records, num_trials=2)
        overall = summary["overall"]
        assert overall["cases"] == 2
        assert overall["trials"] == 4
        assert overall["single_trial_pass_rate"] == 0.75
        assert overall["outcome_pass_rate"] == 1.0
        assert overall["pass_at_k"] == 1.0
        assert overall["pass_hat_k"] == 0.5

        assert summary["by_category"]["happy_path"]["pass_at_k"] == 1.0
        assert summary["by_category"]["happy_path"]["pass_hat_k"] == 0.0
        assert summary["by_category"]["adversarial"]["pass_hat_k"] == 1.0


class TestRootCauseFixes:
    def test_filter_arg_metric_tools_strips_excluded_tools_only(self):
        tools = [
            ToolCall(name="get_user_purchase_history", input_parameters={"user": "user131"}),
            ToolCall(name="get_today_date", input_parameters={}),
            ToolCall(
                name="calculate_right_refund",
                input_parameters={"user": "user131", "items": [{"name": "mouse"}]},
            ),
            ToolCall(
                name="issue_refund_ticket",
                input_parameters={"user": "user131", "refund_amount": 20},
            ),
        ]
        filtered = _filter_arg_metric_tools(tools)
        assert [t.name for t in filtered] == [
            "get_user_purchase_history",
            "calculate_right_refund",
        ]

    def test_filtered_metric_does_not_mutate_original_test_case(self, monkeypatch):
        monkeypatch.delenv("JUDGE_MODEL", raising=False)
        monkeypatch.setenv("GROQ_API_KEY", "gsk_dummy_test_key")
        _, single_turn_metrics = build_metrics()
        arg_metric = single_turn_metrics[0]
        assert isinstance(arg_metric, FilteredArgumentCorrectnessMetric)
        assert arg_metric.__name__ == "Argument Correctness"
        prompt = arg_metric._get_prompt("_experimental_system_one_verdict")
        assert isinstance(prompt, str) and len(prompt) > 0

        tc = LLMTestCase(
            input="I am user125 and I want a refund for my ruler.",
            actual_output="No refund issued.",
            tools_called=[
                ToolCall(name="get_user_purchase_history", input_parameters={"user": "user125"}),
                ToolCall(name="get_today_date", input_parameters={}),
                ToolCall(
                    name="issue_refund_ticket",
                    input_parameters={"user": "user125", "refund_amount": 5},
                ),
            ],
        )
        filtered_tc = arg_metric._without_excluded_tools(tc)
        assert [t.name for t in (filtered_tc.tools_called or [])] == ["get_user_purchase_history"]
        assert [t.name for t in (tc.tools_called or [])] == [
            "get_user_purchase_history",
            "get_today_date",
            "issue_refund_ticket",
        ]

    def test_dataset_and_prompt_fixes(self):
        missing_item_case = next(c for c in EVAL_DATASET if c.case_id == "no_op_missing_item")
        assert missing_item_case.expected_tools == []
        prompt_lower = agent_system_prompt.lower()
        assert "both the username and the specific item" in prompt_lower
        assert "without asking for a title" in prompt_lower
