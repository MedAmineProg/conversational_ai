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

from server.intents import CANONICAL_INTENTS, EQUIVALENCE_GROUPS, ORPHAN_ALIASES


class IntentMapper:
    """Normalizes classifier output and checks cross-tier agreement."""

    def to_canonical(self, intent: str) -> str:
        """Resolve an orphan/unrecognized intent onto a canonical one."""
        if intent in CANONICAL_INTENTS:
            return intent
        return ORPHAN_ALIASES.get(intent, "unclear_request")

    def are_equivalent(self, intent_a: str, intent_b: str) -> bool:
        """True if two (already-canonicalized) intents should count as agreement."""
        if intent_a == intent_b:
            return True
        return any(
            intent_a in group and intent_b in group
            for group in EQUIVALENCE_GROUPS
        )

    def all_canonical_intents(self) -> Iterable[str]:
        return sorted(CANONICAL_INTENTS)
