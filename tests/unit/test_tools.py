from datetime import date

import pytest

from agent.data import REFUND_TICKETS, reset_state
from agent.objects import PurchaseItem
from agent.tools import (
    calculate_right_refund,
    get_today_date,
    get_user_purchase_history,
    issue_refund_ticket,
)


@pytest.fixture(autouse=True)
def _clean_ticket_store():
    """Ensure every unit test starts and ends with an empty mock ticket store."""
    reset_state()
    yield
    reset_state()


class TestTools:
    """Unit tests for refund tools and mock ticket state."""

    def test_get_user_purchase_history_valid_user(self):
        result = get_user_purchase_history.invoke({"user": "user123"})
        assert "book" in str(result).lower()
        assert "23" in str(result)

    def test_get_user_purchase_history_invalid_user(self):
        result = get_user_purchase_history.invoke({"user": "nonexistent"})
        assert "no username found" in str(result).lower()

    def test_get_today_date_returns_iso_format(self):
        result = get_today_date.invoke({})
        # Should be YYYY-MM-DD format
        assert len(result) == 10
        assert result.count("-") == 2

    def test_get_today_date_uses_mock_env_var(self, monkeypatch):
        monkeypatch.setenv("MOCK_TODAY_DATE", "2026-10-28")
        assert get_today_date.invoke({}) == "2026-10-28"

        monkeypatch.delenv("MOCK_TODAY_DATE", raising=False)
        assert get_today_date.invoke({}) == date.today().isoformat()

    def test_calculate_right_refund_valid_items(self):
        items = [PurchaseItem(name="book")]
        result = calculate_right_refund.invoke({"user": "user123", "items": items})
        assert "23" in str(result)

    def test_calculate_right_refund_multiple_items(self):
        items = [PurchaseItem(name="desk_lamp"), PurchaseItem(name="mouse")]
        result = calculate_right_refund.invoke({"user": "user131", "items": items})
        assert "48" in str(result)

    def test_issue_refund_ticket_mutates_store_and_resets(self):
        assert REFUND_TICKETS == []

        result = issue_refund_ticket.invoke({"user": "user123", "refund_amount": 23})
        assert "issued" in str(result).lower()
        assert "23" in str(result)
        assert len(REFUND_TICKETS) == 1
        assert REFUND_TICKETS[0]["user"] == "user123"
        assert REFUND_TICKETS[0]["refund_amount"] == 23
        assert REFUND_TICKETS[0]["ticket_id"] == "TKT-0001"

        reset_state()
        assert REFUND_TICKETS == []


class TestPurchaseItem:
    """Test Pydantic models."""

    def test_purchase_item_creation(self):
        item = PurchaseItem(name="book")
        assert item.name == "book"

    def test_purchase_item_validation(self):
        with pytest.raises(ValueError):
            PurchaseItem(name="")  # Empty name should fail
