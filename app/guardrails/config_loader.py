from pathlib import Path
from dotenv import load_dotenv

from nemoguardrails import RailsConfig, LLMRails

load_dotenv()

CONFIG_PATH = Path(__file__).parent

# Load the central configuration
config = RailsConfig.from_path(str(CONFIG_PATH))

print("Central guardrails configuration loaded successfully!")

# Initialize NeMo Guardrails
rails = LLMRails(config)

print("NeMo Guardrails initialized successfully!")
