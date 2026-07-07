"""Multi-turn conversation state for phone calls.

Extracted verbatim (behavior-preserving) from the old main.py. State is kept
in-process, keyed by Twilio CallSid — which means it does NOT survive a restart
and will not work across multiple worker processes. That's fine for a single
demo instance; swapping the dict for Redis behind this same interface is the
documented path to horizontal scaling.
"""

import time
from typing import Any, Dict, Optional

CONVERSATION_TIMEOUT = 300  # seconds before an idle conversation is dropped


class ConversationStore:
    def __init__(self, timeout: int = CONVERSATION_TIMEOUT):
        self._states: Dict[str, Dict[str, Any]] = {}
        self._timeout = timeout

    def get(self, call_sid: str) -> Dict[str, Any]:
        """Get or create conversation state for a call."""
        if call_sid not in self._states:
            self._states[call_sid] = {
                "turn_count": 0,
                "previous_intent": None,
                "context": [],
                "start_time": time.time(),
            }
        return self._states[call_sid]

    def drop(self, call_sid: str) -> None:
        self._states.pop(call_sid, None)

    def cleanup_expired(self) -> None:
        now = time.time()
        expired = [
            sid for sid, st in self._states.items()
            if now - st["start_time"] > self._timeout
        ]
        for sid in expired:
            del self._states[sid]


def get_recording_length(previous_intent: Optional[str] = None, turn_count: int = 0) -> int:
    """Pick a Twilio <Record> max_length based on conversational context."""
    if turn_count == 0:  # First turn
        return 15
    elif previous_intent in ["greeting", "yes_no_question", "confirmation"]:
        return 8  # Short responses expected
    elif previous_intent in ["complex_request", "complaint", "technical_issue"]:
        return 20  # Longer explanations expected
    else:
        return 12  # Default for follow-up


def should_continue_conversation(intent: str, turn_count: int) -> bool:
    """Decide whether to prompt for another turn or hang up."""
    if turn_count >= 5:  # Limit conversation length
        return False

    continue_intents = [
        "greeting", "question", "request_info", "clarification",
        "yes_no_question", "follow_up", "partial_request",
    ]
    end_intents = [
        "goodbye", "thank_you", "complaint_resolved", "transfer_request",
        "emergency", "satisfied",
    ]

    if intent in end_intents:
        return False
    elif intent in continue_intents:
        return True
    else:
        return turn_count < 3  # Default: continue for first few turns
