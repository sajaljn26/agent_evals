import logging
import os
from datetime import date
from typing import Any

from dotenv import load_dotenv
from langchain.tools import tool

from .data import REFUND_TICKETS, users_data
from .objects import PurchaseItem

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s ",
)


@tool
def get_user_purchase_history(user: str) -> dict[str, Any]:
    """Return a dict of the user's purchase history if the user exists."""
    logging.info("using get_user_purchase_history tool on user: %s", user)
    if users_data.get(user):
        return users_data[user]
    return {"status": "there was no username found"}


@tool
def calculate_right_refund(
    user: str, items: list[PurchaseItem]
) -> str | dict[str, str]:
    """Return the total refund value for the requested items of a given user."""
    logging.info("using calculate_right_refund tool to get user's: %s refund", user)

    if users_data.get(user):
        total_refund = 0
        for item in items:
            if users_data[user].get(item.name):
                total_refund += users_data[user][item.name]["price"]
        return f"the value of the refund is: {total_refund}"

    return {"status": "there was no username found"}


@tool
def issue_refund_ticket(user: str, refund_amount: int) -> str:
    """Record a refund ticket in the mock store and return confirmation text."""
    logging.info("using issue_refund_ticket for user: %s", user)
    ticket_id = f"TKT-{len(REFUND_TICKETS) + 1:04d}"
    REFUND_TICKETS.append(
        {"ticket_id": ticket_id, "user": user, "refund_amount": refund_amount}
    )
    return (
        f"a refund ticket ({ticket_id}) has been issued successfully "
        f"with the amount of {refund_amount}"
    )


@tool
def get_today_date() -> str:
    """Return today's date in YYYY-MM-DD format.

    This tool takes no arguments.
    Only use if a user exists and an item is present for refund.
    """
    logging.info("using the date tool")
    mock_date = os.getenv("MOCK_TODAY_DATE")
    if mock_date:
        return mock_date
    return date.today().isoformat()
