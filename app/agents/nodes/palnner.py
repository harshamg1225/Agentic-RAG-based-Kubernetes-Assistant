from app.agents.State import AgentState
from app.config import Settings
import logfire

from pydantic import BaseModel, Field
from langchain_groq import ChatGroq


llm = ChatGroq(
    api_key=Settings.GROQ_API_KEY, model=Settings.GROQ_MODEL, temperature=0.1
)


class PlannerOutput(BaseModel):
    decision: str = Field(
        description="Return exactly 'CONVERSATIONAL' or a refined search query."
    )


structured_llm = llm.with_structured_output(PlannerOutput)


def planner_node(state: AgentState):
    """
    Determines whether retrieval is required using conversation history
    and the latest user message.
    """

    messages = state["messages"]

    # Conversation history excluding the latest message
    history = ""

    for msg in messages[:-1]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history += f"{role}: {msg['content']}\n"

    # Get latest user message
    user_message = messages[-1]["content"] if messages else ""

    prompt = f"""
    You are an intelligent assistant planner.

    Analyze the conversation history and the latest user message.

    CONVERSATION HISTORY:
    {history}

    LATEST USER MESSAGE:
    {user_message}

    TASK:
    1. If the latest message is a greeting or a question
       answerable using conversation history, return CONVERSATIONAL.
    2. If the question requires technical documentation or
       external retrieval, return a refined search query.
    3. Do not classify every technical follow-up as conversational.
    4. If the latest message refers to previous technical context
       but needs additional documentation, create a standalone
       search query using the relevant conversation context.

    Return only the structured decision.
    """

    with logfire.span("Planner Decision"):
        result = structured_llm.invoke(prompt)

        decision = result.decision.strip()

        logfire.info(f"Intent identified: {decision}")

    if decision.upper() == "CONVERSATIONAL":
        return {
            "current_query": "CONVERSATIONAL",
            "status": "Handling conversationally using memory.",
            "plan": ["Intent: Conversational", "Retrieval: Skipped"],
        }

    return {
        "current_query": decision,
        "status": f"Technical research needed. Searching for: {decision}",
        "plan": ["Intent: Technical", f"Search Term: {decision}"],
    }
