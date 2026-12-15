from nemoguardrails.actions import action
from nemoguardrails.actions.rail_outcome import (
    RailOutcome,
    TransformTarget,
)
 
from app.experiments.sensitive_information.secret_scanner import (
    scan_and_mask_secrets,
)


@action()
async def mask_secrets_on_input(text: str) -> RailOutcome:
    masked_text, detected_types = scan_and_mask_secrets(text)

    if masked_text == text:
        return RailOutcome.allow(reason="No secrets detected.")

    return RailOutcome.transform(
        [(TransformTarget.USER_MESSAGE, masked_text)],
        reason="Sensitive credentials were masked.",
        metadata={"detected_types": detected_types},
    )
