"""FastAPI dependency providers.

Routes declare `Depends(get_assistant)` etc.; these pull the singletons the
lifespan built onto `app.state`. Tests override them via
`app.dependency_overrides` to inject fakes without loading any models.
"""

from fastapi import Request

from server.services.assistant import AssistantService
from server.services.conversation import ConversationStore


def get_assistant(request: Request) -> AssistantService:
    return request.app.state.assistant


def get_classifier(request: Request):
    return request.app.state.classifier_manager


def get_conversation_store(request: Request) -> ConversationStore:
    return request.app.state.conversation_store


def get_db_ops():
    from server.database import operations as db_ops
    return db_ops
