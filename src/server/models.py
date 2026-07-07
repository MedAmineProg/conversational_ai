"""Pydantic request/response models shared across routers."""

from typing import Any, Dict, Optional

from pydantic import BaseModel


class STTResponse(BaseModel):
    transcribed_text: str


class TextToSpeechRequest(BaseModel):
    text: str


class NLURequest(BaseModel):
    text: str


class NLUResponse(BaseModel):
    intent: str
    entities: Optional[Dict[str, Any]] = None
    confidence: Optional[float] = None
    text: str  # the original transcribed text passed through NLU


class ReplyRequest(BaseModel):
    intent: str
    user_text: str
    entities: Optional[Dict[str, Any]] = None


class GenerateReplyRequest(BaseModel):
    intent: str
    user_text: str
    entities: Optional[Dict[str, Any]] = None
    staff_available: Optional[bool] = True


class ReplyResponse(BaseModel):
    reply_text: str


class TokenRequest(BaseModel):
    identity: Optional[str] = None


class ClassifierSwitchRequest(BaseModel):
    type: str
