from app.experiments.sensitive_information.secret_scanner import scan_and_mask_secrets

test_inputs = [
    "My API key is sk-1234567890abcdef1234567890abcdef",
    "My AWS key is AKIAIOSFODNN7EXAMPLE",
    "My password is test12345",
    "My token is Bearer abc123XYZ",
    "Hello, explain Kubernetes pods",
]

for text in test_inputs:
    masked_text, detected_types = scan_and_mask_secrets(text)

    print("\nOriginal:", text)
    print("Masked:", masked_text)
    print("Detected:", detected_types)
