import logfire
from app.agents.State import AgentState
from app.config import Settings
from langchain_groq import ChatGroq


# Direct Groq call - the LLM Gateway (portkey routing/fallback/caching) arrived in

llm = ChatGroq(
    api_key=Settings.GROQ_API_KEY, model=Settings.GROQ_MODEL, temperature=0.1
)


def generate_node(state: AgentState):
    """
    Synthesizes a response using technical documentation
    and conversation history.
    """

    query = state["current_query"]
    messages = state["messages"]

    # Get conversation history (excluding latest message)
    history_str = ""

    for msg in messages[:-1]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history_str += f"{role}: {msg['content']}\n"

    # Get the latest user message
    user_message = messages[-1]["content"] if messages else ""

    if query == "CONVERSATIONAL":
        logfire.info("Generating conversational response using memory")

        prompt = f"""
        You are a friendly and helpful Enterprise AI Assistant.

        Answer the user's latest message using the conversation history.

        CONVERSATION HISTORY:
        {history_str}

        LATEST MESSAGE:
        {user_message}
        """

    else:
        logfire.info("Generating technical RAG response.")

        max_context_chars = 25000
        full_text = ""

        for doc in state["documents"]:
            # Handle LangChain Document objects or plain strings
            doc_text = doc.page_content if hasattr(doc, "page_content") else str(doc)

            if len(full_text) + len(doc_text) <= max_context_chars:
                full_text += doc_text + "\n\n"
            else:
                logfire.warning("Context truncated to fit Groq TPM limits")
                break

        prompt = f"""
        You are a senior Technical Architect.
        Answer the question using the technical context provided.

        TECHNICAL CONTEXT:
        {full_text}

        CONVERSATION HISTORY:
        {history_str}

        USER QUESTION:
        {user_message}
        """

    # Invoke LLM for both conversational and technical queries
    with logfire.span("LLM Synthesis"):
        try:
            response = llm.invoke(prompt)
            content = response.content

            logfire.info("Response synthesised via LLM.")

            return {
                "final_answer": content,
                "status": "Response generated.",
                "plan": state["plan"],
                "messages": [{"role": "assistant", "content": content}],
            }

        except Exception as e:
            logfire.error(f"LLM generation failed: {e}")
            raise
