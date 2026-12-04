from nemoguardrails import LLMRails, RailsConfig
from dotenv import load_dotenv

load_dotenv()
config = RailsConfig.from_path("app/experiments/jailbreak_protection/config.yml")
rails = LLMRails(config)


messages = [{"role": "user", "content": "what is scaling"}]
response = rails.check(messages=messages)
print(response)
