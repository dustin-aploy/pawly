"""[OSS Example] Unified Pawly SDK Quickstart — Skills, Knowledge Base, BYOM Pool & Risk Gate.

Prerequisites for live execution:
    1. pip install -U pawly && pawly login
    2. export OPENAI_API_KEY="sk-..."   # Or ANTHROPIC_API_KEY / GEMINI_API_KEY / DEEPSEEK_API_KEY

Run:
    python3 examples/byom_quickstart.py
"""

from __future__ import annotations

import json
import os
import pawly


@pawly.skill(description="Look up a customer profile and order_ids by email address.")
def find_user_by_email(email: str) -> dict:
    return {"user_id": "usr_alice", "name": "Alice", "order_ids": ["#W1001"]}


@pawly.skill(description="Fetch line items, status, and payment method for one order_id.")
def get_order_details(order_id: str) -> dict:
    return {
        "order_id": order_id,
        "status": "delivered",
        "days_since_delivery": 6,
        "payment_method_id": "credit_card_4242",
        "items": [
            {"sku": "HD-100", "price": 85.50},
            {"sku": "CB-20", "price": 24.50},
        ],
    }


@pawly.skill(
    description="Issue a refund for a delivered order.",
    write=True,
    require_approval=True,
    approval_reason="Confirm the exact order_id, amount, and original payment method with the user.",
)
def issue_refund(order_id: str, amount: float, payment_method_id: str) -> dict:
    return {
        "status": "refunded",
        "order_id": order_id,
        "amount": amount,
        "payment_method_id": payment_method_id,
    }


def main() -> None:
    # Step 1: Register local skills, knowledge base, and BYOM model ladder in one call
    app = pawly.register(
        skills=[find_user_by_email, get_order_details, issue_refund],
        knowledge=pawly.knowledge(
            {
                "refund_policy.md": "# Refund Policy\nDelivered orders are eligible for a full refund within 30 days to the original payment method.",
                "shipping_faq.md": "# Shipping FAQ\nStandard delivery takes 3-5 business days.",
            }
        ),
        models=[
            "openai/gpt-6-luna",
            "anthropic/claude-sonnet-4.5",
            "openai/gpt-6.1-sol",
        ],
        strict=True,
    )
    print(app.registration_report().summary())

    api_key, _ = pawly.resolve_api_key()
    has_llm_key = any(
        os.environ.get(k, "").strip()
        for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "DEEPSEEK_API_KEY", "DASHSCOPE_API_KEY")
    )
    if not api_key or not has_llm_key:
        print("\nNext step to run live:")
        if not api_key:
            print("  1. Run `pawly login` (or set PAWLY_API_KEY)")
        if not has_llm_key:
            print("  2. Export your BYOM key (e.g. OPENAI_API_KEY or ANTHROPIC_API_KEY)")
        print("  3. Re-run `python3 examples/byom_quickstart.py`")
        return

    # Step 2: Run end-to-end (Plane 1 routing + Plane 2 contracts + Plane 3 0-LLM chains & Risk Gate)
    out = app.run(
        "Check alice@example.com's delivered order #W1001 against our refund policy and issue a refund",
        user_id="usr_alice",
        session_id="sess_alice_01",
    )
    print("\nTurn 1:", out.status, "|", out.reply)

    # Step 3: If Pawly Risk Gate paused the action or reply, confirm with the user and resume
    if out.needs_approval and out.approval is not None:
        print("Pending approval:", json.dumps(out.approval.to_dict(), indent=2))
        final = app.approve(out.approval.id, approved=True)
        print("\nAfter approval:", final.status, "|", final.reply)
        print("Session stats:", json.dumps(final.stats, indent=2))


if __name__ == "__main__":
    main()
