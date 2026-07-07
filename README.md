# Call Assistant

A voice call assistant that answers phone calls (via Twilio), transcribes speech (Whisper), classifies caller intent through a hybrid rule-based/ML/LLM pipeline, and replies with synthesized speech (pyttsx3, or Azure/Google/ElevenLabs if configured).

Originally built as a university capstone project; this README reflects the actual current state of the code, not the project's academic write-up.

## How it works

```
caller audio ──▶ Whisper STT ──▶ hybrid NLU ──▶ reply generator ──▶ TTS ──▶ caller
                                     │                  │
                              rule ▸ ALBERT ▸ LLM   template or LLM,
                              (escalates only         KB-backed
                               when unsure)
```

- **STT**: OpenAI Whisper (`small`, GPU-accelerated if available), with audio preprocessing (gain normalization, silence filtering, format detection).
- **NLU**: a genuine three-tier cascade, not a single model —
  1. A fast, free weighted-keyword rule classifier handles the common, obvious cases.
  2. If it isn't confident, an ALBERT transformer (`vineetsharma/customer-support-intent-albert`) takes over.
  3. If neither tier is confident, an LLM call adjudicates. With no LLM provider configured, this tier fails closed and the app falls back to whichever of rule/ALBERT scored higher — it never crashes for lack of an API key.
- **Reply generation**: LLM-generated replies when a provider is configured, otherwise hand-written templates per intent, with a small SQLite knowledge base for FAQ-style answers.
- **TTS**: pyttsx3 by default (no setup required); Azure, Google Cloud, or ElevenLabs if you provide credentials.
- **Telephony**: Twilio handles both real phone calls (TwiML) and an in-browser softphone.

## Directory structure

```
Call Assistant/
├── pyproject.toml               # Packaging (installable `server`), deps, console script, pytest config
├── src/
│   ├── server/                  # FastAPI backend, an installable package (see Quick Start)
│   │   ├── app.py              # create_app() factory + lifespan (builds singletons on app.state)
│   │   ├── __main__.py         # entrypoint: `python -m server`
│   │   ├── config.py           # central pydantic-settings Settings (all env vars)
│   │   ├── intents.py          # single source of truth for the intent taxonomy
│   │   ├── models.py           # Pydantic request/response models
│   │   ├── dependencies.py     # FastAPI Depends providers
│   │   ├── routers/            # thin HTTP/WebSocket handlers (pages, stt, nlu, reply, voice, realtime, health)
│   │   ├── services/           # assistant core (pipeline), telephony (Twilio), conversation (state)
│   │   ├── nlu/                # the classifier cascade — see "NLU classifiers" below
│   │   ├── audio_processing/   # stt.py (Whisper), tts.py (multi-provider TTS)
│   │   ├── core/               # LLM provider management, reply generation, caching
│   │   ├── database/           # SQLAlchemy models + operations (staff, hours, KB, call log)
│   │   └── .env.example        # All supported env vars, documented
│   └── client/                  # Static HTML/JS, served by the FastAPI app (no build step)
├── tests/                       # pytest suite (unit + hermetic API integration tests)
├── .github/workflows/ci.yml     # CI: install + pytest on push/PR
├── config/requirements.txt      # Core runtime deps (mirrors pyproject; used by CI/docs)
├── assets/                      # Images and the Swagger UI dark theme
├── scripts-utils/                # Standalone dev/eval scripts and datasets (not imported by the server)
├── documentation/                # Technical write-ups and planning docs
├── capstone-report/              # LaTeX source for the academic report (own git history)
└── presentation/                 # Slide deck source and speaker notes
```

## Quick start

1. **Install the package** (editable, from the repo root):
   ```bash
   pip install -e .
   ```
   Optional extras, install only what you need:
   ```bash
   pip install -e ".[albert]"                             # ALBERT tier of the hybrid NLU (transformers, torch)
   pip install -e ".[dev]"                                # test suite (pytest, httpx)
   pip install -r src/server/requirements_llm.txt        # cloud LLM providers (Groq, OpenRouter, Google AI, HF)
   pip install -r src/server/requirements_local_llm.txt  # local/quantized LLM inference (torch, bitsandbytes)
   pip install -r src/server/tts_requirements.txt         # Azure / Google Cloud / ElevenLabs TTS
   ```

2. **Configure environment variables** (all optional — see below for what happens with none set):
   ```bash
   cp src/server/.env.example src/server/.env
   ```
   Fill in whichever provider keys you plan to use.

3. **Run the server** — works from any directory (the app is a proper package):
   ```bash
   python -m server
   # or, equivalently, the installed console script:
   call-assistant
   ```
   First run downloads the Whisper model (~500MB) and the ALBERT model, so it'll take a minute.

4. **Open `http://localhost:8000/`** in a browser. This is served by the running app, not opened as a local file — the client pages call back to `/token`, `/nlu/`, `/tts/`, etc.

### Without any API keys configured

The app is designed to degrade gracefully rather than fail:
- No LLM key → replies use templates, NLU cascade never reaches its LLM tier (rule/ALBERT only).
- No TTS provider key → falls back to pyttsx3 (local, no network).
- No Twilio credentials → `/token` and the phone-call endpoints return an error, but every other endpoint (`/nlu/`, `/reply/`, `/tts/`, `/stt/`) works fine.

## Client pages

All served by the FastAPI app — open them via the URLs below, not as local files:

| URL | What it is |
|---|---|
| `/` | Main UI: Twilio browser softphone + a manual audio upload/record test against the full pipeline |
| `/conversation-test.html` | Microphone or text input against the full STT → NLU → reply → TTS pipeline |
| `/test.html` | Minimal Twilio Device connectivity smoke test |
| `/static/llm-classifier-test.html` | Text-only NLU tester — classify text, switch classifier modes, inspect confidence/method per tier |

## NLU classifiers

Selectable via `INTENT_CLASSIFIER_TYPE` in `.env` (default: `hybrid`):

| Mode | What it does |
|---|---|
| `hybrid` | The rule → ALBERT → LLM cascade described above. Recommended default. |
| `albert` | Just the rule-based fast path + ALBERT fallback (no LLM tier). |
| `llm` | LLM only. |
| `enhanced` | A BART zero-shot classifier over a smaller 6-intent set. Needs `spacy` and `datasets` installed separately (not in core requirements) — falls back to `llm` if missing. |
| `legacy` | The original plain keyword/regex classifier. |

Runtime controls: `GET /classifier/info` (current mode + per-tier usage stats), `POST /classifier/switch`, `POST /classifier/clear-cache`.

## Known limitations

- The ALBERT model is trained on a general e-commerce support dataset, not this app's specific domain — it's a genuine second opinion, not a perfect one, and will occasionally misclassify short or ambiguous phrases.
- `src/server/nlu/enhanced_ensemble_weighting.py` exists but isn't wired into any running code path.
- Historical evaluation numbers in `documentation/` and `capstone-report/` predate this NLU rewrite and the removal of a non-functional "optimized" classifier mode — treat them as a record of an earlier iteration, not a current benchmark.
- The capstone report itself (`capstone-report/`) is a separate, independent git repository with its own in-progress edits; it is not kept in sync with the code automatically.

## Configuration reference

- **LLM providers**: `src/server/core/llm_config.py` reads `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `GOOGLE_AI_API_KEY`, `HUGGINGFACE_API_KEY`, `OLLAMA_ENABLED` from the environment. Multiple can be enabled at once; see `src/server/IMPLEMENTATION_GUIDE.md` for provider-specific notes.
- **TTS**: `src/server/tts_config.json` sets the default provider; `ELEVENLABS_API_KEY`, `AZURE_SPEECH_KEY`, `GOOGLE_APPLICATION_CREDENTIALS` override via env.
- **Twilio**: `TWILIO_ACCOUNT_SID`, `TWILIO_API_KEY_SID`, `TWILIO_API_KEY_SECRET`, `TWILIO_TWIML_APP_SID`, `TWILIO_AUTH_TOKEN`, `TWILIO_CALLER_ID` — required only for the phone-call features.

See `src/server/.env.example` for the full list with defaults.

## Testing

```bash
pip install -e ".[dev]"
pytest
```

The suite mixes fast unit tests (rule classifier, intent mapper, config, DB ops)
with hermetic API integration tests that drive the HTTP layer through a
`TestClient` with fake dependencies — so `pytest` runs in seconds and never
downloads Whisper or ALBERT. CI runs the same command on every push/PR
(`.github/workflows/ci.yml`). Importing the app (`import server.app`) has no
side effects: models load only when the server actually starts.
