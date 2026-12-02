# TaskVera — Multilingual Voice-Enabled Central AI Assistant Contract (Person 1 Integration Guide)

This document defines the validated **Person 2** backend service contracts, schemas, security boundaries, external service disclosures, and **Person 1** API/database/security/UI integration requirements for TaskVera's Multilingual Voice-Enabled Central AI Assistant.

---

## 1. Completed Person 2 Services & Entrypoints

| Service Module | Primary Entrypoint(s) | Responsibility |
| --- | --- | --- |
| `backend/app/services/assistant_language_service.py` | `resolve_language_context()`, `detect_unicode_script()`, `normalize_stt_detected_language()`, `validate_supported_language()` | Deterministic `en`/`hi`/`bn` validation, Unicode Devanagari/Bengali detection, STT tag normalization, safe fallback, and response-language precedence |
| `backend/app/services/speech_to_text_service.py` | `transcribe_audio(audio_bytes, filename, language=None)` | Groq Whisper (`whisper-large-v3-turbo`) STT for `en`, `hi`, `bn`, and auto-detection; magic-signature & size bounds; no forced English translation |
| `backend/app/services/assistant_router_service.py` | `route_assistant_request(request, execution_context=None)` | Single-call Groq (`openai/gpt-oss-120b`) multilingual intent routing (`en`, `hi`, `bn`, Hinglish, Banglish, Hindi/Bengali code-switching), prompt-injection resistance, multilingual secret-solicitation filter, localized fallback clarifications |
| `backend/app/services/central_assistant_service.py` | `handle_assistant_request(request, execution_context=None)` | Language handshake with trusted `AssistantExecutionContext`, isolated module dispatch (`mail`, `calendar`, `bills`, `smart_forms`, paused `todo`, `general_qna`), localized user replies/clarifications, Vault/raw-content redaction |
| `backend/app/services/text_to_speech_service.py` | `synthesize_speech()`, `synthesize_speech_safe()`, `synthesize_speech_async()`, `synthesize_speech_safe_async()`, `list_supported_tts_voices()` | Swappable neural TTS (`TTSProvider` protocol; default `EdgeTTSProvider` via `edge-tts>=7.3.0`), `en`/`hi`/`bn` voice allowlists, rate control (`0.75..1.50`), sensitive-speech guard, text-only fallback |
| `backend/app/services/voice_assistant_service.py` | `transcribe_voice_draft()`, `handle_voice_assistant_turn()`, `handle_voice_assistant_turn_async()`, `get_voice_assistant_capabilities()` | End-to-end voice/text turn orchestration bridging STT -> Central Assistant -> optional/mutable TTS with editable transcript support and strict non-executing approval gates |

---

## 2. External Service Privacy, Reliability & Deployment Disclosures (STT, LLM & Edge TTS)

1. **Edge TTS is an online external cloud service — NOT offline and NOT private on-device TTS:**
   - Default `EdgeTTSProvider` transmits assistant text passed to synthesis externally over WebSockets/HTTPS (`wss://` / `https://` on port `443`) to Microsoft Edge speech servers (`edge-tts >= 7.3.0`).
   - Do **not** describe `edge-tts` as offline, air-gapped, private, or SLA-guaranteed. Text synthesized into speech leaves TaskVera's server.
   - Spoken playback is restricted by the sensitive-speech guard in `text_to_speech_service.py` (never pass raw secrets, OTPs, PINs, Vault answers, OAuth tokens, or unredacted sensitive emails to TTS).
2. **External Groq API processing (LLM & Whisper STT):**
   - `groq_service.py` (`openai/gpt-oss-120b`) and `speech_to_text_service.py` (`whisper-large-v3-turbo`) transmit prompts, safe metadata, and uploaded voice audio externally to Groq APIs over HTTPS.
   - Require `GROQ_API_KEY` in `backend/.env` (never committed, logged, or returned to clients). Respect Groq RPM/TPM/daily quotas.
3. **Network Restrictions & Availability Expectations:**
   - Corporate firewalls, egress proxies, or sandboxed environments blocking outbound DNS/port `443` WebSockets to Microsoft Edge endpoints (or Microsoft throttling/protocol changes) will make Edge TTS unreachable (`unavailable_fallback`).
   - Availability of `edge-tts` is **not guaranteed** in production. `TTSProvider` is intentionally abstracted (`TASKVERA_TTS_PROVIDER` or dependency injection) so Edge TTS can be replaced with a commercial SLA TTS or self-hosted offline engine without changing `voice_assistant_service.py`.
   - **Mandatory graceful fallback:** Person 1's API and UI must ALWAYS return the full text `AssistantResponse` cleanly if either STT or TTS is unavailable, timed out (`DEFAULT_TTS_TIMEOUT_SECONDS=15.0`, max `30.0`, `max_retries=0`), or blocked by network policy (fallback to typed text input when STT fails; text-only response when TTS fails/muted/disabled).

---

## 3. Supported Voices, Languages & Mismatch Behavior

- **Supported Languages:** `"en"`, `"hi"`, `"bn"` (`DEFAULT_RESPONSE_LANGUAGE = "en"`).
- **Allowlisted Neural Voices (`SUPPORTED_TTS_VOICE_CATALOG`):**
  - `en`: `en-US-AriaNeural` (default), `en-US-GuyNeural`, `en-US-JennyNeural`, `en-IN-NeerjaNeural`, `en-IN-PrabhatNeural`, `en-GB-SoniaNeural`, `en-GB-RyanNeural`
  - `hi`: `hi-IN-SwaraNeural` (default), `hi-IN-MadhurNeural`
  - `bn`: `bn-IN-TanishaaNeural` (default), `bn-IN-BashkarNeural`, `bn-BD-NabanitaNeural`, `bn-BD-PradeepNeural`
- **Voice/Language Rules:**
  - Direct `text_to_speech_service.synthesize_speech*` calls strictly reject unsupported voices or cross-language voice mismatches (`ValueError`).
  - `voice_assistant_service` selects the voice after Central Assistant resolves `response_language`: if a client still passes a cached allowlisted voice from another language, it safely falls back to the default allowlisted voice for `response_language` and attaches a diagnostic `tts.warning`.

---

## 4. Required Person 1 Authenticated Endpoints & Workflows

> FastAPI routes, PostgreSQL/Neon persistence, session auth/ownership, OAuth storage, persisted approvals, replay/concurrency locks, and frontend UI remain **Person 1** deliverables and are NOT implemented in Person 2 modules.

1. **`GET /assistant/voice/capabilities` (Authenticated):**
   - Calls `get_voice_assistant_capabilities()` to provide supported languages (`en`, `hi`, `bn`), voice catalog, speed bounds (`0.75..1.50`), audio formats/size caps (`10 MB`), and non-approval safety notices.
2. **`POST /assistant/voice/transcribe` (Authenticated — Editable Transcript Workflow):**
   - Accepts multipart audio upload (`Content-Type: multipart/form-data`).
   - Enforces file size `<= 10 MB` (`MAX_AUDIO_FILE_SIZE`) before buffering/decoding, plus supported extension & container signature checks via `transcribe_voice_draft(audio_bytes, filename, language=optional_hint)` (supports `.flac`, `.mp3`, `.mp4`, `.mpeg`, `.mpga`, `.m4a`, `.ogg`, `.wav`, `.webm`).
   - Note: STT accepts transcripts up to `20,000` chars (`MAX_TRANSCRIPT_LENGTH`), whereas `AssistantUserRequest` caps turns at `5,000` chars (`MAX_ASSISTANT_MESSAGE_LENGTH`); UI must allow users to review/edit/shorten transcripts before submission.
   - Persists/associates the server-detected STT language tag (`detected_language`) strictly **server-side** (in user-owned draft/session state or signed server token bound to `user_id` + draft ID) and returns `VoiceTranscriptDraft` to the client. Never accept `stt_detected_language` back from the client body.
3. **`POST /assistant/turn` (Authenticated — Unified Typed, Edited-Transcript, or Audio Turn):**
   - Validates client request against `VoiceAssistantTurnRequest` (or `AssistantUserRequest`) — never trusting `stt_detected_language`, `execution_context`, or privilege flags from client JSON.
   - Reconstructs `AssistantExecutionContext.from_trusted_backend(...)` strictly server-side after checking:
     - Authenticated `user_id` ownership of the draft/session, emails, events, bills, and Vault profile items.
     - Verified active OAuth scopes (`has_gmail_access`, `has_calendar_access`) and explicit backend authorization booleans (`authorize_mail_fetch`, `authorize_calendar_context_fetch`, `authorize_bills_fetch`, `authorize_gmail_form_discovery`, `authorize_vault_matching`).
     - Server-stored `stt_detected_language` from the verified draft/STT result.
   - Calls `handle_voice_assistant_turn_async(...)` (or sync worker equivalent).
   - Supports response-language preference (`preferred_response_language`), mute (`muted=True`), enable toggle (`speaking_enabled=False`), voice (`tts_voice`), and speed (`tts_speed`).
   - Returns `assistant_response`, `response_language`, visible `transcript`, and optional `audio/mpeg` bytes (`tts.audio_bytes`, strictly in-memory `stored_on_disk=False`) when `tts.status == "synthesized"`, or seamlessly returns text-only when `tts.status != "synthesized"`.
4. **Separate Explicit Approval & Execution Endpoints (`Person 1` owned):**
   - Persist proposed `ProposedActionDescription` records (`action_id`, `module`, `action_type`, canonical `payload`, `integrity_fingerprint`, `user_id`, status `pending_approval`) in PostgreSQL before returning proposals to the client.
   - Execution endpoints must require an authenticated explicit UI confirmation against the persisted `action_id` + matching `user_id` + fresh OAuth check + exact `integrity_fingerprint` re-verification.

---

## 5. Audio/Transcript Privacy, Approval, Audit & Replay/Concurrency Rules

- **No voice approval:** Saying *"yes"*, *"approve"*, *"haan bhej do"*, or *"হ্যাঁ পাঠিয়ে দাও"* in speech NEVER authorizes any write action (`approved=False`, `auto_execute_allowed=False`, `executed=False`, `voice_input_is_approval=False`, `voice_output_is_confirmation=False`).
- **In-memory audio & transcript hygiene:**
  - Person 2 services keep raw uploaded audio and synthesized TTS MP3 bytes strictly in memory (`stored_on_disk=False`). Person 1 must NOT save raw uploaded audio files or TTS audio blobs permanently to disk or object storage.
  - Never log raw transcripts, audio bytes, email bodies, bill/form secrets, API keys, OAuth tokens, or Vault values. Log only anonymized request IDs, formats, byte sizes, language codes, status codes, and exception class names.
  - Persist transcripts only in ephemeral user-owned draft/session history with user visibility and deletion controls if chat history is enabled.
- **User ownership, OAuth & To-Do boundary:**
  - Verify resource ownership (`user_id == record.owner_id`) and active OAuth permissions per request before populating `AssistantExecutionContext` or executing approved actions.
  - To-Do Planner remains paused (`todo` returns `workflow_status="skipped"` cleanly).
- **Exact-detail, single-use approval, concurrency & replay protection (Person 1 DB layer):**
  - Bind every approval exclusively to `(user_id, proposal_id, integrity_fingerprint)` inside a transactional database check (`SELECT ... FOR UPDATE` or atomic compare-and-set `UPDATE ... WHERE status = 'pending_approval' AND expires_at > NOW()`).
  - Require fresh user approval if any action payload detail changes after proposal preparation.
  - Reject duplicate/replayed submissions (`409 Conflict`) once an approval token/proposal is consumed (`status = 'executed'` or `'consumed'`), and support request idempotency keys on execution endpoints.
- **Immutable Audit Logging (Person 1 DB layer):**
  - Record an append-only audit event for every voice transcription metadata event (without raw audio), assistant turn metadata, approval granted/rejected decision, and external write attempt (`timestamp`, `user_id`, `request_id`, `proposal_id`, `integrity_fingerprint`, `module`, `action_type`, `outcome`, without storing raw secrets or tokens).
