from pathlib import Path
from dotenv import load_dotenv
from nemoguardrails import RailsConfig, LLMRails

load_dotenv()

config_path = Path(__file__).parent / "guardrails"

print("Loading configuration...")

config = RailsConfig.from_path(str(config_path))

print("Configuration loaded successfully!")

print("Initializing NeMo Guardrails...")

rails = LLMRails(config)

print("NeMo Guardrails initialized successfully!")
