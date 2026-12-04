# ------------------------------------------------ #
# CRITICAL: logfire must be configured before all other imports
# so that spans feom all modhules are captured from the start.

# ------------------------------------------------- #
import logfire
import os
from dotenv import load_dotenv
from pydantic import BaseModel
from typing import Optional
import traceback

load_dotenv()


# Now safe to import app modhules -  logfire is already active

from fastapi import FastAPI, Response
from app.agents.graph import rag_agent
from app.guardrails.rails import initialize_rails, guard


# Initialize FastAPI
app = FastAPI(title="Enterprise Agentic RAG API")
logfire.configure(token=os.getenv("LOGFIRE_TOKEN"))


@app.on_event("startup")
def startup_event():
    initialize_rails()


class QueryRequest(BaseModel):
    q: str
    thread_id: Optional[str] = "default_user"


@app.get("/")
def home():
    return {"message": "Enterprise Langgraph RAG API is live."}


@app.get("/graph")
def get_graph_image():
    """
    Return the Mermaid image off the agent's workflow.
    """
    try:
        png_bytes = rag_agent.get_graph().draw_mermaid_png()
        return Response(content=png_bytes, media_type="image/png")
    except Exception as e:
        return {"error": f"Could not generate graph image:{e}"}


@app.post("/query")
def query(request: QueryRequest):
    """
    Executes the LangGraph RAG flow with memory using a post request
    """
    q = request.q
    thread_id = request.thread_id

    initial_state = {
        "messages": [{"role": "user", "content": q}],
        "current_query": q,
        "documents": [],
        "plan": ["start"],
        "status": "Initializing Graph...",
    }

    # configuration for memory (thread ID)
    config = {"configurable": {"thread_id": thread_id}}

    try:
        # Gate 1 : NeMO guardrails- blocks off-topic , jailbreaks, and handles dialog
        rail_fired, rail_response = guard(q)

        if rail_fired:
            logfire.info(f"Request blocked by guardrails | thread={thread_id}")

            return {
                "question": q,
                "answer": rail_response,
                "thought_process": ["Intent:Guardrails Fired", "Retrieval:skipped"],
                "status": "Blocked by guardrails.",
                "source": [],
            }

        # langgraph RAG pipeline
        # Run the graph synchronously to preserve logfire context variables
        final_output = rag_agent.invoke(initial_state, config=config)

        return {
            "question": q,
            "answer": final_output.get("final_answer"),
            "thought_process": final_output.get("plan"),
            "status": final_output.get("status"),
            "source": final_output.get("documents", []),
        }

    except Exception as e:
        print("\n ============== Langraph error")
        traceback.print_exc()
        print("============================================")

        logfire.error(f"Backend Execution Failed:{e}")

        return {
            "question": q,
            "answer": "I apologize, but i encountered an internal error while proceesing your request. please try again later.",
            "thought_process": ["Error encountered during execution"],
            "status": "error",
            "source": [],
        }
