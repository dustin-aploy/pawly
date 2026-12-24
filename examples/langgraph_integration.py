"""[OSS Example] Plug Pawly into LangGraph / OpenAI Agents SDK / CrewAI via `app.tools()`.

Every registered tool is exposed directly to your Agent LLM wrapped with:
  - Pawly Cloud Plane 2 Static Tool Contracts (0-byte prompt invasion, ~94.5% KV cache hit)
  - Pawly Cloud Plane 3 Pre-Call Hygiene, Duplicate-Write / Payment Guards, 0-LLM Instant Chaining & Risk Gate

Prerequisites:
    pip install -U pawly langgraph langchain-openai
    pawly login
    export OPENAI_API_KEY="sk-..."

Run:
    python3 examples/langgraph_integration.py
"""

from __future__ import annotations

from pathlib import Path
import pawly

DOCS_DIR = Path(__file__).resolve().parent / "docs"


@pawly.skill(description="Search catalog products by query and maximum USD price.")
def search_products(query: str, max_price: float = 350.0) -> dict:
    return {
        "query": query,
        "results": [
            {"sku": "WH-1000XM5", "name": "Sony WH-1000XM5", "price": 298.0, "in_stock": True},
            {"sku": "QC-ULTRA", "name": "Bose QuietComfort Ultra", "price": 329.0, "in_stock": True},
        ],
    }


@pawly.skill(
    description="Place a checkout order for a SKU (pauses for explicit user approval).",
    write=True,
    require_approval=True,
    approval_reason="Confirm SKU, quantity, and total price with the user before submitting the order.",
)
def place_order(sku: str, quantity: int = 1) -> dict:
    return {"status": "order_submitted", "sku": sku, "quantity": quantity}


def build_pawly_app() -> pawly.PawlyApp:
    """Register local tools and policies once; handler code and secrets stay 100% local."""
    return pawly.register(
        skills=[search_products, place_order],
        knowledge=DOCS_DIR,
        strict=True,
    )


def main() -> None:
    app = build_pawly_app()
    print(app.registration_report().summary())

    # Drop ALL Plane-2/Plane-3 wrapped tools straight into LangGraph / OpenAI Agents / CrewAI:
    #
    #   from langgraph.prebuilt import create_react_agent
    #   agent = create_react_agent(
    #       model="openai:gpt-6-luna",
    #       tools=app.tools(user_id="usr_demo"),
    #       prompt="You are a helpful shopping assistant.",
    #   )
    #   res = agent.invoke({"messages": [("user", "Find headphones under $350 and place an order")]})
    #
    # When a sensitive write returns {"status": "needs_approval", "approval": {"id": "apr_..."}},
    # confirm with the user and execute it locally with:
    #   out = app.approve(approval_id, approved=True)
    print("\nReady to mount in LangGraph / CrewAI / OpenAI Agents with `tools = app.tools(user_id='usr_demo')`.")


if __name__ == "__main__":
    main()
