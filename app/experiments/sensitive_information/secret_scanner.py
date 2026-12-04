import re
from typing import List, Tuple


SECRET_PATTERNS = {
    "OPENAI_API_KEY": r"\bsk-[A-Za-z0-9_-]{20,}\b",
    "AWS_ACCESS_KEY": r"\bAKIA[0-9A-Z]{16}\b",
    "GITHUB_TOKEN": r"\bgh[pousr]_[A-Za-z0-9]{20,}\b",
    "SLACK_TOKEN": r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b",
    "JWT": (
        r"\beyJ[A-Za-z0-9_-]+\."
        r"eyJ[A-Za-z0-9_-]+\."
        r"[A-Za-z0-9_-]+\b"
    ),
    "BEARER_TOKEN": (r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+"),
    "PASSWORD": (
        r"(?i)\b(?P<label>password|passwd|pwd)"
        r"(?P<separator>\s+(?:is\s+)?|[:=]\s*)"
        r"['\"]?(?P<value>[^'\"\s,;]+)"
    ),
    "PRIVATE_KEY": (
        r"-----BEGIN (?:RSA |EC |OPENSSH )?"
        r"PRIVATE KEY-----[\s\S]*?"
        r"-----END (?:RSA |EC |OPENSSH )?"
        r"PRIVATE KEY-----"
    ),
}


def scan_and_mask_secrets(
    text: str,
) -> Tuple[str, List[str]]:

    masked_text = text
    detected_types = []

    for secret_type, pattern in SECRET_PATTERNS.items():
        matches = list(re.finditer(pattern, masked_text))

        if matches:
            detected_types.append(secret_type)

            if secret_type == "PASSWORD":
                masked_text = re.sub(
                    pattern,
                    lambda m: (
                        f"{m.group('label')}{m.group('separator')}<PASSWORD_MASKED>"
                    ),
                    masked_text,
                )
            else:
                masked_text = re.sub(
                    pattern,
                    f"<{secret_type}_MASKED>",
                    masked_text,
                )

    # Important: return must be outside the for loop
    return masked_text, detected_types
