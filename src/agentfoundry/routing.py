from math import isfinite

from agentfoundry.inference.decider import INTENT_CRITERIA, DeciderClient, IntentCategory
from agentfoundry.inference.errors import InferenceServiceError


def route_request(text: str, client: DeciderClient) -> tuple[IntentCategory, float]:
    decision = client.choose_intent(text)
    if decision.category not in INTENT_CRITERIA:
        raise InferenceServiceError("Decider returned an unsupported intent")
    confidence = decision.confidence
    if not isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        raise InferenceServiceError("Decider returned an invalid confidence")
    return decision.category, confidence
