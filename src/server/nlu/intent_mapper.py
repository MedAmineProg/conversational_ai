"""
Reconciles the intent names used by the different classifier tiers
(rule-based, ALBERT, LLM) so the hybrid cascade in classifier_config.py
can compare their outputs meaningfully.

Design note: several intents exist under two spellings across the codebase
(e.g. "speak_to_agent" vs "agent_availability") because core/reply_generator.py
already ships a distinct, hand-written response template for each. Rather than
force one name over the other (which would throw away that reply variety),
this module treats such pairs as EQUIVALENT for cross-tier agreement checks
while leaving each tier free to return its own native name.
"""

from typing import Iterable

# Canonical intents recognized across the system (mirrors the set used by
# nlu/llm_intent_classifier.py's ALL_INTENTS, the broadest of the tiers).
CANONICAL_INTENTS = {
    "greeting", "goodbye", "thank_you", "leave_message", "ask_hours",
    "speak_to_agent", "confirm", "deny", "general_inquiry", "product_inquiry",
    "complaint", "appointment", "pricing", "location", "emergency",
    "technical_support", "agent_availability", "appointment_booking",
    "message_taking", "information_request", "transfer_request",
    "unclear_request", "other_request",
}

# Groups of intents that should be treated as agreeing with one another when
# comparing predictions across classifier tiers, even though they're spelled
# differently and each has its own reply template.
_EQUIVALENCE_GROUPS = [
    {"speak_to_agent", "agent_availability", "transfer_request"},
    {"appointment", "appointment_booking"},
    {"leave_message", "message_taking"},
    {"general_inquiry", "information_request", "product_inquiry"},
]

# Intents produced by the ALBERT model (trained on the Bitext customer-support
# dataset) that have no equivalent anywhere else in the system and no reply
# template of their own — mapped onto the closest canonical intent instead.
_ORPHAN_ALIASES = {
    "feedback": "other_request",
    "billing_support": "information_request",
    "account_support": "information_request",
}


class IntentMapper:
    """Normalizes classifier output and checks cross-tier agreement."""

    def to_canonical(self, intent: str) -> str:
        """Resolve an orphan/unrecognized intent onto a canonical one."""
        if intent in CANONICAL_INTENTS:
            return intent
        return _ORPHAN_ALIASES.get(intent, "unclear_request")

    def are_equivalent(self, intent_a: str, intent_b: str) -> bool:
        """True if two (already-canonicalized) intents should count as agreement."""
        if intent_a == intent_b:
            return True
        return any(
            intent_a in group and intent_b in group
            for group in _EQUIVALENCE_GROUPS
        )

    def all_canonical_intents(self) -> Iterable[str]:
        return sorted(CANONICAL_INTENTS)
