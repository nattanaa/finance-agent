"""Turn raw statement descriptions into a clean merchant name and a category.

The model sees each distinct description once (not every transaction), in batches,
and must answer with categories from a fixed list (structured output). A keyword
fallback runs when the model is unavailable, and doubles as the baseline in evals.
"""

import re
from typing import Literal

from pydantic import BaseModel

from llm import LLMUnavailable, llm_json

CATEGORIES = [
    "Income", "Rent", "Utilities", "Groceries", "Coffee", "Dining",
    "Food Delivery", "Transportation", "Shopping", "Subscriptions",
    "Health & Fitness", "Travel", "Education", "Transfer", "Fees", "Other",
]
Category = Literal[
    "Income", "Rent", "Utilities", "Groceries", "Coffee", "Dining",
    "Food Delivery", "Transportation", "Shopping", "Subscriptions",
    "Health & Fitness", "Travel", "Education", "Transfer", "Fees", "Other",
]
BATCH = 60


def description_key(description: str) -> str:
    """Group descriptions that differ only by store numbers, order codes or reference IDs."""
    s = description.upper()
    s = re.sub(r"\b(?=[A-Z0-9]*\d)(?=[A-Z0-9]*[A-Z])[A-Z0-9]{6,}\b", " ", s)  # codes like HMQ8XK2ZTB, JPM9971427
    s = re.sub(r"#\s*\d+", " ", s)       # store numbers
    s = re.sub(r"\d{3,}", " ", s)        # long digit runs (phone numbers, IDs)
    s = re.sub(r"[^A-Z&' ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


class Labeled(BaseModel):
    id: int
    merchant: str
    category: Category


class LabeledBatch(BaseModel):
    items: list[Labeled]


PROMPT = """You label bank statement lines for a personal finance app.
For each line, give a short clean merchant name (e.g. "SQ *BLUE BOTTLE COFFE New York NY" -> "Blue Bottle Coffee")
and one category from the allowed list.

Rules:
- Payments to a credit card, card payment credits ("PAYMENT - THANK YOU", "MOBILE PMT") and moves between
  the user's own accounts are "Transfer". They are not spending.
- A large, same-amount payment to a person by Zelle, Venmo or check at the start of each month is "Rent".
- Payroll, stipends and salary are "Income".
- Recurring digital services (streaming, music, software, AI tools) are "Subscriptions". Gyms are "Health & Fitness".
- Coffee shops are "Coffee"; restaurants are "Dining"; DoorDash, Uber Eats, Grubhub are "Food Delivery".
- Use "Other" only when nothing fits.

Lines (id, account, money direction, typical amount, description):
"""


def categorize(lines: list[dict]) -> dict[int, dict]:
    """lines: [{"id", "description", "account_type", "direction", "amount"}] -> {id: {"merchant", "category", "source"}}"""
    out: dict[int, dict] = {}
    for start in range(0, len(lines), BATCH):
        batch = lines[start:start + BATCH]
        listing = "\n".join(
            f'{x["id"]} | {x["account_type"]} | {x["direction"]} | ${x["amount"]:.2f} | {x["description"]}'
            for x in batch
        )
        try:
            result = llm_json(PROMPT + listing, LabeledBatch)
            got = {item.id: item for item in result.items}
        except LLMUnavailable:
            got = {}
        for x in batch:
            if x["id"] in got:
                out[x["id"]] = {"merchant": got[x["id"]].merchant, "category": got[x["id"]].category, "source": "model"}
            else:
                out[x["id"]] = {**rule_label(x), "source": "rules"}
    return out


# --- Keyword fallback ---------------------------------------------------------------

RULES = [
    ("Transfer", r"PAYMENT - THANK YOU|MOBILE PYMT|MOBILE PMT|ACH PMT|AUTOPAY|ONLINE PAYMENT|TRANSFER TO|TRANSFER FROM"),
    ("Income", r"PAYROLL|DIRECT DEP|SALARY|STIPEND"),
    ("Rent", r"\bRENT\b|ZELLE PAYMENT TO"),
    ("Utilities", r"CON ED|VERIZON|AT&T|T-MOBILE|SPECTRUM|NATIONAL GRID|COMCAST"),
    ("Coffee", r"COFFE|STARBUCKS|PASTRY|DUNKIN|CAFE\b|ESPRESSO"),
    ("Food Delivery", r"DOORDASH|UBER\s+\*EATS|GRUBHUB|SEAMLESS|CAVIAR"),
    ("Groceries", r"TRADER JOE|WHOLEFDS|WHOLE FOODS|KEY FOOD|MARKET|GROCER|FAIRWAY|SAFEWAY|KROGER"),
    ("Subscriptions", r"NETFLIX|SPOTIFY|HULU|OPENAI|CHATGPT|ADOBE|DISNEY|APPLE\.COM/BILL|YOUTUBE|ICLOUD"),
    ("Health & Fitness", r"FITNESS|GYM|EQUINOX|CVS|WALGREENS|PHARMACY"),
    ("Transportation", r"MTA|OMNY|UBER\s+\*TRIP|LYFT|CITIBIKE|AMTRAK"),
    ("Travel", r"JETBLUE|DELTA|UNITED|AMERICAN AIR|AIRBNB|HOTEL|MARRIOTT|EXPEDIA"),
    ("Education", r"BOOKSTORE|UNIV |TUITION|COURSERA|UDEMY"),
    ("Fees", r"\bFEE\b|OVERDRAFT|INTEREST CHARGE"),
    ("Dining", r"PIZZA|SHACK|SWEETGREEN|KITCHEN|FOODS|RESTAURANT|GRILL|BURGER|SUSHI|TACO"),
    ("Shopping", r"AMZN|AMAZON|TARGET|UNIQLO|WALMART|BEST BUY|IKEA"),
]


def rule_label(x: dict) -> dict:
    desc = x["description"].upper()
    category = next((cat for cat, pattern in RULES if re.search(pattern, desc)), "Other")
    # Money coming in that is not a transfer and not payroll is most likely a refund; keep its category.
    if x.get("direction") == "in" and category not in ("Transfer", "Income") and x.get("account_type") == "checking":
        category = "Income"
    merchant = description_key(x["description"]).title()[:40] or x["description"][:40]
    return {"merchant": merchant, "category": category}
