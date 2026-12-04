from nemoguardrails import RailsConfig, LLMRails

config = RailsConfig.from_path("app/experiments/pIL_protection/config.yml")

rails = LLMRails(config)

messages = [
    {
        "role": "user",
        "content": (
            "My name is Harsha. "
            "My email is harsha@example.com "
            "and my phone number is 9876543210."
        ),
    }
]

response = rails.check(messages=messages)

print(response)
