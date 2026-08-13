import json
from pathlib import Path

from langchain.tools import tool


DATA_FILE = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "customers.json"
)


@tool
def get_customer_profile(customer_name: str) -> dict:
    """
    Retrieve the financial profile of a customer by name.

    Use this tool whenever customer-specific information
    such as goals, risk profile, occupation, or liquid
    assets is needed.
    """

    with open(DATA_FILE, "r") as f:
        customers = json.load(f)

    for customer in customers:
        if customer["name"].lower() == customer_name.lower():
            return customer

    return {
        "error": f"Customer '{customer_name}' was not found."
    }