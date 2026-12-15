# ------------------------------------------------
# Configure Logfire before application imports
# ------------------------------------------------

import os
import logfire
from dotenv import load_dotenv

load_dotenv()

logfire.configure(token=os.getenv("LOGFIRE_TOKEN"))

# ------------------------------------------------
# Application imports
# ------------------------------------------------

import traceback

from typing import Optional
from fastapi import FastAPI, Response, HTTPException
from pydantic import BaseModel

from app.agents.graph import rag_agent
from app.guardrails.rails import guard


# ------------------------------------------------
# FastAPI initialization
# ------------------------------------------------

app = FastAPI(title="Enterprise Agentic RAG API")


@app.on_event("startup")
async def startup_event():
    logfire.info("Enterprise Agentic RAG API started")


# ------------------------------------------------
# Request schema
# ------------------------------------------------


class QueryRequest(BaseModel):
    q: str
    thread_id: Optional[str] = "default_user"


# ------------------------------------------------
# Home endpoint
# ------------------------------------------------


@app.get("/")
def home():
    return {"message": "Enterprise LangGraph RAG API is live."}


# ------------------------------------------------
# Graph visualization
# ------------------------------------------------


@app.get("/graph")
def get_graph_image():
    try:
        png_bytes = rag_agent.get_graph().draw_mermaid_png()

        return Response(content=png_bytes, media_type="image/png")

    except Exception as e:
        logfire.error(f"Graph visualization failed: {e}")

        return {"error": f"Could not generate graph image: {e}"}


# ------------------------------------------------
# Main query endpoint
# ------------------------------------------------


@app.post("/query")
async def query(request: QueryRequest):

    original_query = request.q.strip()
    thread_id = request.thread_id or "default_user"

    if not original_query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    try:
        # ----------------------------------------
        # GATE 1: NeMo Guardrails
        # ----------------------------------------

        logfire.info(f"Running input guardrails | thread={thread_id}")

        guard_result = await guard(original_query)

        # ----------------------------------------
        # BLOCKED REQUEST
        # ----------------------------------------

        if not guard_result["allowed"]:
            logfire.info(
                f"Request blocked by guardrails | "
                f"reason={guard_result['reason']} | "
                f"thread={thread_id}"
            )

            return {
                "question": original_query,
                "answer": guard_result["response"],
                "thought_process": [
                    "NeMo input validation",
                    f"Request handled: {guard_result['reason']}",
                    "LangGraph execution skipped",
                ],
                "status": "Blocked by guardrails",
                "source": [],
            }

        # ----------------------------------------
        # SANITIZED QUERY
        # ----------------------------------------

        sanitized_query = guard_result["query"]

        logfire.info(f"Request passed input guardrails | thread={thread_id}")

        # ----------------------------------------
        # GATE 2: LangGraph Agentic RAG
        # ----------------------------------------

        initial_state = {
            "messages": [{"role": "user", "content": sanitized_query}],
            "current_query": sanitized_query,
            "documents": [],
            "plan": ["start"],
            "status": "Initializing Graph...",
        }

        config = {"configurable": {"thread_id": thread_id}}

        final_output = await rag_agent.ainvoke(initial_state, config=config)

        # ----------------------------------------
        # FINAL RESPONSE
        # ----------------------------------------

        return {
            "question": original_query,
            "answer": final_output.get("final_answer"),
            "thought_process": final_output.get("plan"),
            "status": final_output.get("status"),
            "source": final_output.get("documents", []),
        }

    except Exception as e:
        traceback.print_exc()

        logfire.error(f"Backend execution failed: {str(e)}")

        return {
            "question": original_query,
            "answer": (
                "I apologize, but I encountered an internal "
                "error while processing your request."
            ),
            "thought_process": ["Error encountered during execution"],
            "status": "error",
            "source": [],
        }

