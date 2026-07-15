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
| `hybrid` | The cascade: rule → in-domain model → LLM. Tier-2 is the fine-tuned model when trained, else ALBERT. Recommended default. |
| `finetuned` | Just the in-domain fine-tuned tier (embedding + trained head). Best cheap/offline accuracy; needs the model trained (see [Evaluation](#evaluation)). |
| `albert` | Rule-based fast path + ALBERT fallback (no LLM). Note: ALBERT is domain-mismatched — prefer `finetuned`. |
| `llm` | LLM only. |
| `enhanced` | A BART zero-shot classifier over a smaller 6-intent set. Needs `spacy` and `datasets` installed separately (not in core requirements) — falls back to `llm` if missing. |
| `legacy` | The original plain keyword/regex classifier. |

Runtime controls: `GET /classifier/info` (current mode + per-tier usage stats), `POST /classifier/switch`, `POST /classifier/clear-cache`.

## Evaluation

A reproducible harness (`python -m evaluation`) scores each tier against a
hand-curated gold set of **559 utterances across all 23 intents**, using
equivalence-aware accuracy (synonymous intents like `speak_to_agent` ≡
`agent_availability` count as matches). Full results, per-intent breakdowns, and
the CLINC150 external check are in [evaluation/results/report.md](evaluation/results/report.md).

**Offline tiers (full 559-example set):**

| Tier | Equiv accuracy | Notes |
|---|---|---|
| rule-based | **0.52** | instant, free; strong on greeting/agent/appointment |
| ALBERT (rule→ALBERT) | **0.52** | ~no lift over rules on this taxonomy (it's trained on e-commerce support, not reception) |
| legacy keyword | 0.19 | only knows 11 of 23 intents |

The honest finding: the rule/ALBERT tiers **cannot distinguish the fine-grained
intents** (`pricing`, `ask_hours`, `confirm`, `deny`, `location`, `thank_you`,
`unclear_request`, `other_request` all score ~0 F1 — they collapse into
`general_inquiry`). ALBERT adds nothing because it's trained on e-commerce
support, not this reception taxonomy.

### Fine-tuned in-domain tier closes most of the gap — cheaply

Training an in-domain model (frozen `all-MiniLM-L6-v2` embeddings + a logistic
head) on the gold set gives a fast, free tier that actually learns the fine
intents. Evaluated leakage-free on a held-out test split, with the baselines
scored on the **same** split (see [finetuned_report.md](evaluation/results/finetuned_report.md)):

| Tier | Equiv accuracy (held-out) | Notes |
|---|---|---|
| rule-based | 0.60 | 0 F1 on the fine intents |
| ALBERT | 0.60 | no lift over rules |
| **fine-tuned (this model)** | **0.82** | 5-fold CV: **0.81 ± 0.005**; recognizes pricing/ask_hours/confirm/deny/… |

Train it (model is gitignored, regenerated like ALBERT is downloaded):

```bash
pip install -e ".[finetune]"
python -m evaluation.train_intent_model
```

When present, the fine-tuned model becomes the hybrid's **tier-2** (rule →
fine-tuned → LLM), replacing ALBERT; its calibrated confidence also makes the
cascade escalate genuinely-ambiguous inputs to the LLM instead of the rule
tier's flat 0.95. The LLM tier remains the strongest (≈0.91 on a clean
46-example spot-check) and is reserved for the hardest cases.

### STT-noise augmentation (train/serve robustness)

The classifier's real input is Whisper output, not clean text. Training only on
clean utterances leaves a train/serve gap. `python -m evaluation.augment_stt`
round-trips the gold set through TTS → a phone-like degradation (band-limit +
white noise) → Whisper to create realistically-noisy variants, and
`train_intent_model --augment` runs a leakage-safe 2×2 (variants stay in their
original's split). Result:

| Train ↓ / Test → | clean test | noisy test |
|---|---|---|
| clean only | 0.821 | 0.595 |
| **clean + noisy** | 0.821 | **0.649** |

Adding noisy variants improves accuracy on degraded (realistic) input by **+5.4
points with zero regression on clean input**, so it's shipped by default when
present. (The noisy-test absolute is lower because heavy ASR noise genuinely
destroys some intent signal — you can't recover "greeting" from "Kind of.".
This approximates ASR-style variation, not true phone-line noise.)

### Review-logging flywheel

The best data is real usage. Set `LOG_NLU_SAMPLES=true` (opt-in — it records
user utterances) and every prediction is appended to `data/review_queue.jsonl`
(gitignored). Then: `python -m evaluation.review_samples` builds a
lowest-confidence-first labeling worklist → correct the intents and save
confirmed rows as `data/reviewed.jsonl` → `train_intent_model` folds them into
training automatically. This is how the fine-tuned tier gets better over time
on the phrasings your callers actually use.

### Tuned escalation threshold

The trainer also tunes `hybrid_confidence_threshold` from the fine-tuned tier's
out-of-fold calibration (no live LLM calls needed). The finding: the tier is
well-calibrated (higher confidence → higher accuracy), and because it (~0.82)
and the LLM (~0.91) are close, **expected hybrid accuracy is nearly flat
(~0.90–0.91) across thresholds — the threshold is mostly a *cost* dial, not an
accuracy one.** So the tuned default is **0.65** (down from 0.75): the lowest
value where the cheap tier matches the LLM's accuracy, which cuts LLM
escalations from **~72% → ~59% at equal accuracy**. Lower it (~0.45) to roughly
halve LLM calls for ~1 point of accuracy. Full trade-off table in
[finetuned_report.md](evaluation/results/finetuned_report.md).

**Status of the LLM + full-hybrid rows:** measuring those at scale needs an LLM
key with headroom above the Groq free tier's per-minute token limit (it
throttles the ~500-call batch). The same harness completes them:

```bash
python -m evaluation --tiers rule,finetuned,llm --clinc --threshold-sweep
```

These numbers **replace the previously fabricated "commercial comparison"** (which
used `random`-generated competitor scores). Caveats: the in-domain gold set is
author-written (indicative, not an independent gold standard) with low support on
rare intents; CLINC150 maps only partially to this taxonomy and is reported
separately as a generalization/OOS spot-check.

## Known limitations

- ALBERT is trained on a general e-commerce support dataset, not this app's taxonomy, and the evaluation shows it adds no lift over the rule tier — it's now only the hybrid's tier-2 *fallback* when the in-domain fine-tuned model hasn't been trained. Prefer training the fine-tuned tier (see [Evaluation](#evaluation)).
- The fine-tuned tier is only as good as the gold set it's trained on (559 hand-authored examples, thin on rare intents). Its ~0.82 held-out accuracy is a real improvement over the baselines but not production-grade; real call transcripts would raise it further.
- `src/server/nlu/enhanced_ensemble_weighting.py` exists but isn't wired into any running code path.
- Historical evaluation numbers in `documentation/` and `capstone-report/` predate this NLU rewrite and are not reproducible; the **current, reproducible source of truth is the [Evaluation](#evaluation) section and `evaluation/results/report.md`**. The old fabricated commercial comparison in `scripts-utils/evaluation/commercial_system_comparison.py` is retained only as a record of what was removed — it is not a real benchmark.
- The LLM/hybrid tiers can't be measured at full scale on the Groq free tier (per-minute token throttling); the offline tiers are measured on the full set, the LLM tier on a smaller clean sample. A paid/higher-limit key completes the picture via the same harness.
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
