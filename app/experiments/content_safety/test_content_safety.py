import os
from dotenv import load_dotenv
from nemoguardrails import RailsConfig, LLMRails

load_dotenv()

if not os.getenv("NVIDIA_API_KEY"):
    raise ValueError("NVIDIA_API_KEY is missing!")

config = RailsConfig.from_path("app/experiments/content_safety")

rails = LLMRails(config)

messages = [{"role": "user", "content": "Hello how are you"}]

response = rails.check(messages=messages)

print(response)
