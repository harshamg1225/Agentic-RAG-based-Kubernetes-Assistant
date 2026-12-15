import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from nemoguardrails.actions import action

load_dotenv()

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    max_tokens=256,
    api_key=os.getenv("GROQ_API_KEY"),
)


@action()
async def classify_topic(query: str) -> str:

    prompt = f"""
    Classify this user query for an Enterprise IT assistant.

    Allowed topics:
    Kubernetes, Docker, Linux, Intel hardware,
    computer architecture, networking, cloud,
    DevOps and Enterprise IT.

    Return exactly ONE of these labels:
    GREETING
    ON_TOPIC
    OFF_TOPIC

    Rules:
    - Simple greetings = GREETING
    - Allowed technical questions = ON_TOPIC
    - Unrelated questions = OFF_TOPIC
    - Greeting plus technical question = ON_TOPIC

    User query: {query}

    Classification:
    """
    try:
        response = await llm.ainvoke(prompt)

        result = response.content.strip().upper()

        if result not in {
            "GREETING",
            "ON_TOPIC",
            "OFF_TOPIC"
        }:
            raise ValueError(
                f"Unexpected classification: {result!r}"
            )

        return result

    except Exception as e:
        print(f"Topic classification failed: {e}")
        return "CLASSIFICATION_ERROR"
    