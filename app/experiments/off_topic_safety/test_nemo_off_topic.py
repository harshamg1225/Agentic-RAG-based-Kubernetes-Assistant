from nemoguardrails import RailsConfig, LLMRails
from dotenv import load_dotenv

load_dotenv()

config = RailsConfig.from_path("app/experiments/off_topic_safety")

rails = LLMRails(config)

queries = [
    "Hi",
    "Tell me a joke",
    "Explain Kubernetes pods",
    "Hi, explain Docker containers",
]

for query in queries:
    print(f"\nUser: {query}")

    response = rails.generate(messages=[{"role": "user", "content": query}])

    print("Assistant:", response["content"])
    print("-" * 50)
