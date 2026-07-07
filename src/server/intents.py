"""Single source of truth for the intent taxonomy.

Every classifier tier and the reply generator import their intent names from
here so the vocabulary can't drift out of sync across modules (it previously
lived, subtly inconsistent, in four different files). The string *values* are
load-bearing — they're persisted in call logs and consumed by the client — so
they must not change casually.

`IntentMapper` (nlu/intent_mapper.py) reconciles *external* model outputs to
this canon; it reads its equivalence/alias tables from here.
"""

# --- Legacy / core intents ---
INTENT_LEAVE_MESSAGE = "leave_message"
INTENT_ASK_HOURS = "ask_hours"
INTENT_SPEAK_TO_AGENT = "speak_to_agent"
INTENT_GREETING = "greeting"
INTENT_GOODBYE = "goodbye"
INTENT_THANK_YOU = "thank_you"
INTENT_CONFIRM = "confirm"
INTENT_DENY = "deny"
INTENT_OTHER_REQUEST = "other_request"
INTENT_GENERAL_INQUIRY = "general_inquiry"
INTENT_PRODUCT_INQUIRY = "product_inquiry"

# --- Enhanced NLU intents ---
INTENT_COMPLAINT = "complaint"
INTENT_APPOINTMENT = "appointment"
INTENT_PRICING = "pricing"
INTENT_LOCATION = "location"
INTENT_EMERGENCY = "emergency"
INTENT_TECHNICAL_SUPPORT = "technical_support"
INTENT_AGENT_AVAILABILITY = "agent_availability"
INTENT_APPOINTMENT_BOOKING = "appointment_booking"
INTENT_MESSAGE_TAKING = "message_taking"
INTENT_INFORMATION_REQUEST = "information_request"
INTENT_TRANSFER_REQUEST = "transfer_request"
INTENT_UNCLEAR_REQUEST = "unclear_request"

# Ordered list of every intent the system recognizes — used to build the LLM
# classification prompt and to validate LLM output.
ALL_INTENTS = [
    INTENT_GREETING, INTENT_GOODBYE, INTENT_THANK_YOU,
    INTENT_LEAVE_MESSAGE, INTENT_ASK_HOURS, INTENT_SPEAK_TO_AGENT,
    INTENT_CONFIRM, INTENT_DENY, INTENT_GENERAL_INQUIRY,
    INTENT_PRODUCT_INQUIRY, INTENT_COMPLAINT, INTENT_APPOINTMENT,
    INTENT_PRICING, INTENT_LOCATION, INTENT_EMERGENCY,
    INTENT_TECHNICAL_SUPPORT, INTENT_AGENT_AVAILABILITY,
    INTENT_APPOINTMENT_BOOKING, INTENT_MESSAGE_TAKING,
    INTENT_INFORMATION_REQUEST, INTENT_TRANSFER_REQUEST,
    INTENT_UNCLEAR_REQUEST, INTENT_OTHER_REQUEST,
]

# Set form for fast membership checks.
CANONICAL_INTENTS = frozenset(ALL_INTENTS)

# Groups of intents that should count as *agreeing* when comparing predictions
# across classifier tiers, even though they're spelled differently and each has
# its own reply template (e.g. "speak_to_agent" vs "agent_availability").
EQUIVALENCE_GROUPS = [
    {INTENT_SPEAK_TO_AGENT, INTENT_AGENT_AVAILABILITY, INTENT_TRANSFER_REQUEST},
    {INTENT_APPOINTMENT, INTENT_APPOINTMENT_BOOKING},
    {INTENT_LEAVE_MESSAGE, INTENT_MESSAGE_TAKING},
    {INTENT_GENERAL_INQUIRY, INTENT_INFORMATION_REQUEST, INTENT_PRODUCT_INQUIRY},
]

# Intents produced by the ALBERT model (trained on the Bitext customer-support
# dataset) that have no equivalent here and no reply template of their own —
# mapped onto the closest canonical intent.
ORPHAN_ALIASES = {
    "feedback": INTENT_OTHER_REQUEST,
    "billing_support": INTENT_INFORMATION_REQUEST,
    "account_support": INTENT_INFORMATION_REQUEST,
}
