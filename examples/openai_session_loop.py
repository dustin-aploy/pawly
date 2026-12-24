"""[OSS Example] Custom OpenAI / Anthropic / vLLM Agent Loop using `app.session()`.

Use `app.session()` when you own the LLM client loop directly and want full
Plane 1 (BYOM Compute Routing) + Plane 2 (Static Tool Contracts) + Plane 3
(Guards, 0-LLM Instant Read Chaining, Arithmetic Digests & Model-Driven Risk Gate).

Prerequisites:
    pip install -U pawly openai
    pawly login
    export OPENAI_API_KEY="sk-..."

Run:
    python3 examples/openai_session_loop.py
"""

from __future__ import annotations

import os
from pathlib import Path
import pawly

DOCS_DIR = Path(__file__).resolve().parent / "docs"


@pawly.skill(description="Look up a customer profile and order_ids by email address.")
def find_user_by_email(email: str) -> dict:
    return {"user_id": "usr_alice", "order_ids": ["#W1001"]}


@pawly.skill(description="Fetch line items and payment method for one order_id.")
def get_order_details(order_id: str) -> dict:
    return {
        "order_id": order_id,
        "status": "delivered",
        "payment_method_id": "credit_card_4242",
        "items": [{"sku": "HD-100", "price": 85.50}, {"sku": "CB-20", "price": 24.50}],
    }


@pawly.skill(
    description="Issue a refund for a delivered order.",
    write=True,
    require_approval=True,
    approval_reason="Confirm exact order_id and refund amount before issuing payment.",
)
def issue_refund(order_id: str, amount: float, payment_method_id: str) -> dict:
    return {"status": "refunded", "order_id": order_id, "amount": amount, "payment_method_id": payment_method_id}


def run_custom_openai_loop(task: str, *, user_id: str = "usr_alice") -> str:
    from openai import OpenAI

    app = pawly.register(
        skills=[find_user_by_email, get_order_details, issue_refund],
        knowledge=DOCS_DIR,
        models=["openai/gpt-6-luna", "openai/gpt-6.1-sol"],
        strict=True,
    )
    client = OpenAI()
    sess = app.session(user_id=user_id, system_prompt="You are a careful customer support specialist.")
    sess.add_user_message(task)

    for _ in range(15):
        # Plane 1 + Plane 2: get optimal (model, effort) & static contract-wrapped tools
        req = sess.prepare()
        raw_model = req.model.split("/", 1)[-1]
        resp = client.chat.completions.create(
            model=raw_model,
            messages=req.messages,
            tools=req.tools,
        )

        # Plane 3A + 3B: pre-call hygiene, duplicate-write / payment / safety guards & model-driven Risk Gate
        verdict = sess.review(resp)
        if verdict.should_retry:
            continue
        if verdict.tool_calls:
            # Plane 3C: run local handlers + automatic 0-LLM instant chained downstream reads
            sess.run_tools(verdict.tool_calls)
        if verdict.needs_approval and verdict.approval is not None:
            print(f"[Approval Required] {verdict.approval.tool}({verdict.approval.arguments}): {verdict.approval.reason}")
            # After collecting explicit user confirmation:
            sess.approve(verdict.approval.id, approved=True)
            continue
        if verdict.is_final:
            return verdict.reply

    return ""


def main() -> None:
    if not os.environ.get("OPENAI_API_KEY"):
        print("Set OPENAI_API_KEY and sign in with `pawly login` to run this live OpenAI session loop.")
        return
    reply = run_custom_openai_loop("Check alice@example.com's order #W1001 and refund it if eligible.")
    print("Assistant:", reply)


if __name__ == "__main__":
    main()
