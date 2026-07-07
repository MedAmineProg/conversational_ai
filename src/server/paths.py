"""Filesystem locations, resolved relative to this installed package.

Works regardless of the current working directory (the whole point of the
Phase 0 packaging), so the client/static assets are always found.
"""

from pathlib import Path

_SERVER_DIR = Path(__file__).resolve().parent   # src/server
SRC_DIR = _SERVER_DIR.parent                      # src
REPO_ROOT = SRC_DIR.parent                        # repo root

CLIENT_DIR = SRC_DIR / "client"                   # vanilla HTML/JS client
PUBLIC_DIR = REPO_ROOT / "assets" / "public"      # Swagger dark-theme CSS
