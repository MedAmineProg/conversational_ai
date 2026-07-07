"""Twilio-specific concerns: access tokens, recording download, signature checks.

Keeps all Twilio API / auth / crypto in one place so the voice router only has
to worry about conversation flow. Reads credentials from central settings.
"""

import logging
from typing import Optional

import requests
from requests.auth import HTTPBasicAuth
from twilio.jwt.access_token import AccessToken
from twilio.jwt.access_token.grants import VoiceGrant
from twilio.request_validator import RequestValidator

from server.config import get_settings

logger = logging.getLogger(__name__)

DEFAULT_CLIENT_IDENTITY = "browser_client_user"


def twilio_configured() -> bool:
    s = get_settings()
    return all([
        s.twilio_account_sid, s.twilio_api_key_sid,
        s.twilio_api_key_secret, s.twilio_twiml_app_sid,
    ])


def generate_access_token(identity: Optional[str] = None) -> str:
    """Build a Twilio Voice access token JWT. Raises if creds are missing."""
    s = get_settings()
    if not twilio_configured():
        raise RuntimeError("Twilio credentials not configured on server.")

    client_identity = identity or DEFAULT_CLIENT_IDENTITY
    token = AccessToken(
        s.twilio_account_sid, s.twilio_api_key_sid, s.twilio_api_key_secret,
        identity=client_identity,
    )
    token.add_grant(VoiceGrant(outgoing_application_sid=s.twilio_twiml_app_sid))
    return token.to_jwt()


def base_url_for_host(host: str) -> str:
    """Reconstruct the public base URL Twilio should call back on."""
    protocol = "https" if "ngrok" in host else "http"
    return f"{protocol}://{host}"


def download_recording(recording_url: str) -> Optional[bytes]:
    """Download a Twilio recording using account/API-key auth.

    Returns the audio bytes, or None if the download failed.
    """
    s = get_settings()
    if s.twilio_auth_token:
        auth = HTTPBasicAuth(s.twilio_account_sid, s.twilio_auth_token)
    else:
        auth = HTTPBasicAuth(s.twilio_api_key_sid, s.twilio_api_key_secret)

    resp = requests.get(recording_url, auth=auth)
    logger.info(f"Recording download status: {resp.status_code}")
    if resp.status_code == 200:
        return resp.content
    logger.error(f"Failed to download recording: {resp.status_code}")
    return None


def is_valid_twilio_request(url: str, form_params: dict, signature: Optional[str]) -> bool:
    """Validate an inbound Twilio webhook's X-Twilio-Signature.

    Returns True (skips validation) unless it's explicitly enabled AND an auth
    token is configured — so it never accidentally locks out a dev setup.
    """
    s = get_settings()
    if not s.validate_twilio_signatures:
        return True
    if not s.twilio_auth_token:
        logger.warning("Twilio signature validation enabled but no auth token set; skipping.")
        return True
    validator = RequestValidator(s.twilio_auth_token)
    return validator.validate(url, form_params, signature or "")
