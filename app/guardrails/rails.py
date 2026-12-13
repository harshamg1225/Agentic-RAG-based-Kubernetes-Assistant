from typing import Any, Dict

from app.guardrails.config_loader import rails


async def guard(user_message: str) -> Dict[str, Any]:
    """
    Run NeMo input rails before LangGraph.

    Returns:
        {
            "allowed": bool,
            "query": str,
            "response": str | None,
            "reason": str
        }
    """

    try:
        result = await rails.generate_async(
            messages=[{"role": "user", "content": user_message}],
            options={
                "rails": ["input"],
                "output_vars": True,
                "log": {"activated_rails": True},
            },
        )

        # Extract the generated response.
        response_messages = result.response

        if not response_messages:
            raise RuntimeError("NeMo returned an empty response.")

        rail_content = response_messages[0].get("content", "")

        output_data = result.output_data or {}

        # Retrieve the topic classification set by Colang.
        topic = output_data.get("topic_classification")

        # Retrieve the final user message after input transformations.
        sanitized_query = output_data.get("last_user_message")

        if not sanitized_query:
            sanitized_query = rail_content

        # Topic flows that return a greeting/refusal must not reach RAG.
        if topic in {"GREETING", "OFF_TOPIC", "CLASSIFICATION_ERROR"}:
            return {
                "allowed": False,
                "query": "",
                "response": rail_content,
                "reason": topic,
            }

        # A security rail may explicitly deny the request.
        if output_data.get("allowed") is False:
            return {
                "allowed": False,
                "query": "",
                "response": rail_content,
                "reason": "Security rail blocked the request",
            }

        # Fail closed if the response is neither the original nor
        # a recognized transformed user query.
        if not sanitized_query:
            return {
                "allowed": False,
                "query": "",
                "response": ("Your request could not be validated. Please try again."),
                "reason": "Missing validated input",
            }

        return {
            "allowed": True,
            "query": sanitized_query,
            "response": None,
            "reason": "Input passed guardrails",
        }

    except Exception as exc:
        print(f"NeMo Guardrails error: {exc}")

        # Fail closed: never send an unvalidated query to RAG.
        return {
            "allowed": False,
            "query": "",
            "response": ("I couldn't validate your request. Please try again later."),
            "reason": "Guardrails execution error",
        }
