import logging
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
from groq import APITimeoutError, APIStatusError
from groq.types.audio import Transcription

from app.services import groq_service, speech_to_text_service
from app.services.groq_service import GroqServiceError
from app.services.speech_to_text_service import (
    DEFAULT_STT_MODEL,
    MAX_AUDIO_FILE_SIZE,
    MAX_TRANSCRIPT_LENGTH,
    SpeechToTextResult,
    transcribe_audio,
)


def _sample_audio_bytes(fmt: str = "wav") -> bytes:
    samples = {
        "wav": b"RIFF\x24\x00\x00\x00WAVEfmt ",
        "mp3": b"ID3\x03\x00\x00\x00\x00\x00\x00\xff\xfb\x90\x00",
        "mpga": b"\xff\xfb\x90\x00\x00\x00\x00\x00",
        "m4a": b"\x00\x00\x00\x18ftypM4A ",
        "mp4": b"\x00\x00\x00\x18ftypmp42",
        "ogg": b"OggS\x00\x02\x00\x00",
        "flac": b"fLaC\x00\x00\x00\x22",
        "webm": b"\x1a\x45\xdf\xa3\x9f\x42\x86\x81",
        "mpeg": b"\x00\x00\x01\xba\x44\x00\x04\x00",
    }
    return samples[fmt]


def _mock_groq_client(monkeypatch, *, response=None, side_effect=None):
    fake_client = MagicMock()
    if side_effect is not None:
        fake_client.audio.transcriptions.create.side_effect = side_effect
    else:
        fake_client.audio.transcriptions.create.return_value = response

    monkeypatch.setattr(groq_service, "client", fake_client)
    monkeypatch.setattr(groq_service, "GROQ_API_KEY", "gsk_test_mock_key_secret_12345")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_mock_key_secret_12345")
    return fake_client


def _make_transcription(**overrides):
    payload = {
        "text": "Schedule a team meeting tomorrow at 10 AM.",
        "language": "english",
        "duration": 3.4,
        "task": "transcribe",
        "segments": [
            {
                "id": 0,
                "seek": 0,
                "start": 0.0,
                "end": 3.4,
                "text": "Schedule a team meeting tomorrow at 10 AM.",
                "tokens": [101, 202, 303],
                "temperature": 0.0,
                "avg_logprob": -0.22,
                "compression_ratio": 1.15,
                "no_speech_prob": 0.01,
            }
        ],
        "x_groq": {"id": "req_stt_001"},
    }
    payload.update(overrides)
    return Transcription.model_validate(payload)


def test_transcribe_english_success(monkeypatch):
    fake_client = _mock_groq_client(
        monkeypatch,
        response=_make_transcription(
            text="  Schedule a project review tomorrow at 10 AM.  ",
            language="english",
            duration=4.25,
        ),
    )

    audio = _sample_audio_bytes("wav") + b"SAMPLE_PCM_PAYLOAD"
    result = transcribe_audio(audio, "voice_note.wav", language="en")

    validated = SpeechToTextResult.model_validate(result)
    assert validated.text == "Schedule a project review tomorrow at 10 AM."
    assert validated.requested_language == "en"
    assert validated.detected_language == "en"
    assert validated.language_detection_mode == "explicit"
    assert validated.model == DEFAULT_STT_MODEL == "whisper-large-v3-turbo"
    assert validated.filename == "voice_note.wav"
    assert validated.audio_format == "wav"
    assert validated.audio_size_bytes == len(audio)
    assert validated.translated is False
    assert validated.provider_metadata.task == "transcribe"
    assert validated.provider_metadata.provider_language == "english"
    assert validated.provider_metadata.duration_seconds == 4.25
    assert validated.provider_metadata.segment_count == 1
    assert validated.provider_metadata.confidence is None
    assert validated.provider_metadata.request_id == "req_stt_001"

    # Voice recognition never implies approval or action authorization.
    assert validated.transcript_only is True
    assert validated.requires_user_review is True
    assert validated.is_user_approval is False
    assert validated.auto_execute_allowed is False
    assert validated.action_authorized is False

    fake_client.audio.transcriptions.create.assert_called_once()
    call_kwargs = fake_client.audio.transcriptions.create.call_args.kwargs
    assert call_kwargs["model"] == "whisper-large-v3-turbo"
    assert call_kwargs["language"] == "en"
    assert call_kwargs["response_format"] == "verbose_json"
    assert call_kwargs["file"] == ("voice_note.wav", audio, "audio/wav")
    fake_client.audio.translations.create.assert_not_called()


def test_transcribe_hindi_success_preserves_original_script(monkeypatch):
    hindi_text = "कल सुबह दस बजे मीटिंग शेड्यूल करें और बिजली का बिल जांचें।"
    fake_client = _mock_groq_client(
        monkeypatch,
        response=_make_transcription(
            text=hindi_text,
            language="hindi",
            duration=5.1,
        ),
    )

    result = transcribe_audio(_sample_audio_bytes("mp3"), "hindi_note.mp3", language="hi")

    assert result["text"] == hindi_text
    assert result["requested_language"] == "hi"
    assert result["detected_language"] == "hi"
    assert result["language_detection_mode"] == "explicit"
    assert result["translated"] is False
    assert result["provider_metadata"]["provider_language"] == "hindi"

    call_kwargs = fake_client.audio.transcriptions.create.call_args.kwargs
    assert call_kwargs["language"] == "hi"
    fake_client.audio.translations.create.assert_not_called()


def test_transcribe_bengali_success_preserves_original_script(monkeypatch):
    bengali_text = "আগামীকাল সকাল দশটায় মিটিং নির্ধারণ করুন এবং বিদ্যুৎ বিল দেখুন।"
    fake_client = _mock_groq_client(
        monkeypatch,
        response=_make_transcription(
            text=bengali_text,
            language="bengali",
            duration=4.8,
        ),
    )

    result = transcribe_audio(_sample_audio_bytes("ogg"), "bengali_note.ogg", language="bn")

    assert result["text"] == bengali_text
    assert result["requested_language"] == "bn"
    assert result["detected_language"] == "bn"
    assert result["language_detection_mode"] == "explicit"
    assert result["translated"] is False
    assert result["provider_metadata"]["provider_language"] == "bengali"

    call_kwargs = fake_client.audio.transcriptions.create.call_args.kwargs
    assert call_kwargs["language"] == "bn"
    fake_client.audio.translations.create.assert_not_called()


def test_automatic_language_detection_omits_language_param_and_returns_provider_language(monkeypatch):
    fake_client = _mock_groq_client(
        monkeypatch,
        response=_make_transcription(
            text="আমি ফর্মটি পূরণ করতে চাই।",
            language="bn",
            duration=2.5,
        ),
    )

    result = transcribe_audio(_sample_audio_bytes("webm"), "auto_clip.webm")

    assert result["requested_language"] is None
    assert result["detected_language"] == "bn"
    assert result["language_detection_mode"] == "auto"
    assert result["provider_metadata"]["confidence"] is None

    call_kwargs = fake_client.audio.transcriptions.create.call_args.kwargs
    assert "language" not in call_kwargs
    fake_client.audio.translations.create.assert_not_called()


def test_explicit_language_selection_does_not_invent_missing_provider_language(monkeypatch):
    fake_client = _mock_groq_client(
        monkeypatch,
        response=Transcription(text="Check my inbox please."),
    )

    result = transcribe_audio(_sample_audio_bytes("flac"), "inbox.flac", language="  EN  ")

    assert result["requested_language"] == "en"
    assert result["detected_language"] is None
    assert result["language_detection_mode"] == "explicit"
    assert result["provider_metadata"]["provider_language"] is None
    assert result["provider_metadata"]["confidence"] is None

    call_kwargs = fake_client.audio.transcriptions.create.call_args.kwargs
    assert call_kwargs["language"] == "en"


def test_confidence_remains_none_even_with_whisper_segment_logprobs(monkeypatch):
    _mock_groq_client(
        monkeypatch,
        response=_make_transcription(
            duration=12.4,
            segments=[
                {"id": 0, "text": "Part 1", "avg_logprob": -0.1, "no_speech_prob": 0.001},
                {"id": 1, "text": "Part 2", "avg_logprob": -0.15, "no_speech_prob": 0.002},
            ],
        ),
    )

    result = transcribe_audio(_sample_audio_bytes("wav"), "sample.wav", language="en")

    assert result["provider_metadata"]["segment_count"] == 2
    assert result["provider_metadata"]["duration_seconds"] == 12.4
    assert result["provider_metadata"]["confidence"] is None


@pytest.mark.parametrize("bad_lang", ["fr", "es", "de", "english", "hindi", "", "   ", 123])
def test_invalid_language_rejected_without_calling_groq(monkeypatch, bad_lang):
    fake_client = _mock_groq_client(monkeypatch, response=_make_transcription())

    with pytest.raises(ValueError, match="language|Language"):
        transcribe_audio(_sample_audio_bytes("wav"), "sample.wav", language=bad_lang)  # type: ignore[arg-type]

    fake_client.audio.transcriptions.create.assert_not_called()


@pytest.mark.parametrize("empty_or_invalid_audio", [b"", None, "not bytes", 42])
def test_empty_or_invalid_audio_rejected_before_groq(monkeypatch, empty_or_invalid_audio):
    fake_client = _mock_groq_client(monkeypatch, response=_make_transcription())

    with pytest.raises(ValueError, match="empty|bytes"):
        transcribe_audio(empty_or_invalid_audio, "sample.wav")  # type: ignore[arg-type]

    fake_client.audio.transcriptions.create.assert_not_called()


@pytest.mark.parametrize(
    "bad_filename",
    [
        "notes.txt",
        "form.pdf",
        "audio.aac",
        "voice_no_ext",
        "",
        "   ",
        ".",
        "..",
        ".wav",
        "folder/",
        "folder\\",
        "../../secret/voice.wav",
        "..\\..\\secret\\voice.wav",
        "dir/../voice.wav",
        "voice\x00.wav",
        "voice\n.wav",
        "voice\t.wav",
        "voice\x7f.wav",
    ],
)
def test_unsupported_or_unsafe_filename_rejected_before_groq(monkeypatch, bad_filename):
    fake_client = _mock_groq_client(monkeypatch, response=_make_transcription())

    with pytest.raises(ValueError):
        transcribe_audio(_sample_audio_bytes("wav"), bad_filename)

    fake_client.audio.transcriptions.create.assert_not_called()


@pytest.mark.parametrize(
    ("extension", "expected_format", "expected_mime"),
    [
        ("wav", "wav", "audio/wav"),
        ("mp3", "mp3", "audio/mpeg"),
        ("m4a", "m4a", "audio/mp4"),
        ("ogg", "ogg", "audio/ogg"),
        ("flac", "flac", "audio/flac"),
        ("webm", "webm", "audio/webm"),
        ("mp4", "mp4", "audio/mp4"),
        ("mpeg", "mpeg", "audio/mpeg"),
        ("mpga", "mpga", "audio/mpeg"),
    ],
)
def test_all_supported_audio_formats_and_safe_basename_sanitization(
    monkeypatch, extension, expected_format, expected_mime
):
    fake_client = _mock_groq_client(monkeypatch, response=_make_transcription())
    payload = _sample_audio_bytes(expected_format)
    raw_name = f"C:\\Users\\Alice\\recordings\\VoiceNote.{extension.upper()}"

    result = transcribe_audio(payload, raw_name, language="en")

    assert result["filename"] == f"VoiceNote.{extension.upper()}"
    assert result["audio_format"] == expected_format
    file_tuple = fake_client.audio.transcriptions.create.call_args.kwargs["file"]
    assert file_tuple == (f"VoiceNote.{extension.upper()}", payload, expected_mime)


@pytest.mark.parametrize(
    ("filename", "variant_bytes"),
    [
        ("rf64.wav", b"RF64\xff\xff\xff\xffWAVEfmt "),
        ("ogg_wrapped.flac", b"OggS\x00\x02\x00\x00fLaC"),
        ("padded_raw.mp3", b"\x00\x00\x00\x00\xff\xf3\x90\x00\x00"),
        ("moov_first.m4a", b"\x00\x00\x00\x14moov\x00\x00\x00\x08mvhd"),
        ("mpeg_ts.mpeg", b"\x47" + (b"\x00" * 187) + b"\x47" + (b"\x00" * 187) + b"\x47\x00"),
    ],
)
def test_valid_audio_format_variants_not_falsely_rejected(monkeypatch, filename, variant_bytes):
    fake_client = _mock_groq_client(monkeypatch, response=_make_transcription())

    result = transcribe_audio(variant_bytes, filename, language="en")

    assert result["text"] == "Schedule a team meeting tomorrow at 10 AM."
    fake_client.audio.transcriptions.create.assert_called_once()


@pytest.mark.parametrize(
    ("disguised_bytes", "filename"),
    [
        (b"%PDF-1.7 fake wav", "invoice.wav"),
        (b"PK\x03\x04zip archive", "archive.mp3"),
        (b"\x89PNG\r\n\x1a\nimage data", "image.webm"),
        (b"\xff\xd8\xff\xe0JFIF", "photo.ogg"),
        (b"  <html><script>alert(1)</script></html>", "xss.m4a"),
        (b"\x7fELFexecutable", "bin.flac"),
        (b"RIFF\x20\x00\x00\x00AVI LIST", "video_avi.wav"),
        (_sample_audio_bytes("ogg"), "actually_ogg.wav"),
        (_sample_audio_bytes("wav"), "actually_wav.mp3"),
        (b"plain ascii text pretending to be wav", "plain.wav"),
        (b"plain ascii text pretending to be mp3", "plain.mp3"),
    ],
)
def test_disguised_non_audio_and_mismatched_signatures_rejected(
    monkeypatch, disguised_bytes, filename
):
    fake_client = _mock_groq_client(monkeypatch, response=_make_transcription())

    with pytest.raises(ValueError):
        transcribe_audio(disguised_bytes, filename)

    fake_client.audio.transcriptions.create.assert_not_called()


def test_audio_exceeding_10mb_rejected_without_truncation(monkeypatch):
    fake_client = _mock_groq_client(monkeypatch, response=_make_transcription())
    oversized = _sample_audio_bytes("wav") + b"A" * (
        MAX_AUDIO_FILE_SIZE - len(_sample_audio_bytes("wav")) + 1
    )

    with pytest.raises(ValueError, match="10 MB"):
        transcribe_audio(oversized, "too_large.wav")

    fake_client.audio.transcriptions.create.assert_not_called()


def test_audio_exact_10mb_boundary_succeeds(monkeypatch):
    fake_client = _mock_groq_client(monkeypatch, response=_make_transcription())
    header = _sample_audio_bytes("mp3")
    exact_limit = header + b"B" * (MAX_AUDIO_FILE_SIZE - len(header))

    result = transcribe_audio(exact_limit, "max_ok.mp3")

    assert result["audio_size_bytes"] == MAX_AUDIO_FILE_SIZE
    assert fake_client.audio.transcriptions.create.call_args.kwargs["file"][1] is exact_limit


def test_stt_model_configurable_via_env_var(monkeypatch):
    fake_client = _mock_groq_client(monkeypatch, response=_make_transcription())
    monkeypatch.setenv("GROQ_STT_MODEL", "whisper-large-v3")

    result = transcribe_audio(_sample_audio_bytes("wav"), "sample.wav")

    assert result["model"] == "whisper-large-v3"
    assert fake_client.audio.transcriptions.create.call_args.kwargs["model"] == "whisper-large-v3"


def test_missing_groq_api_key_or_client_raises_safe_error(monkeypatch):
    fake_client = _mock_groq_client(monkeypatch, response=_make_transcription())

    monkeypatch.setattr(groq_service, "GROQ_API_KEY", None)
    with pytest.raises(GroqServiceError, match="GROQ_API_KEY"):
        transcribe_audio(_sample_audio_bytes("wav"), "sample.wav")

    monkeypatch.setattr(groq_service, "GROQ_API_KEY", "valid_key")
    monkeypatch.setenv("GROQ_API_KEY", "   ")
    with pytest.raises(GroqServiceError, match="GROQ_API_KEY"):
        transcribe_audio(_sample_audio_bytes("wav"), "sample.wav")

    monkeypatch.setenv("GROQ_API_KEY", "valid_key")
    monkeypatch.setattr(groq_service, "client", None)
    with pytest.raises(GroqServiceError):
        transcribe_audio(_sample_audio_bytes("wav"), "sample.wav")

    fake_client.audio.transcriptions.create.assert_not_called()


def test_shared_groq_service_missing_key_on_import_raises_runtime_error():
    backend_dir = Path(__file__).resolve().parents[1]
    script = (
        "import os, dotenv; "
        "dotenv.load_dotenv = lambda *a, **k: False; "
        "os.environ.pop('GROQ_API_KEY', None); "
        "import app.services.speech_to_text_service"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(backend_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "RuntimeError: GROQ_API_KEY is missing" in proc.stderr


def test_groq_api_failure_raises_safe_error(monkeypatch):
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/audio/transcriptions")
    resp = httpx.Response(503, request=req)
    sdk_error = APIStatusError(
        "upstream failure with internal details",
        response=resp,
        body={"error": "secret internal info"},
    )
    _mock_groq_client(monkeypatch, side_effect=sdk_error)

    with pytest.raises(GroqServiceError, match="temporarily unavailable") as exc_info:
        transcribe_audio(_sample_audio_bytes("wav"), "sample.wav")

    assert "secret internal info" not in str(exc_info.value)


@pytest.mark.parametrize(
    "timeout_exc",
    [
        APITimeoutError(request=httpx.Request("POST", "https://api.groq.com/openai/v1/audio/transcriptions")),
        TimeoutError("socket timed out"),
        httpx.ReadTimeout("read timeout"),
    ],
)
def test_timeout_raises_safe_groq_service_error(monkeypatch, timeout_exc):
    _mock_groq_client(monkeypatch, side_effect=timeout_exc)

    with pytest.raises(GroqServiceError, match="timed out"):
        transcribe_audio(_sample_audio_bytes("wav"), "sample.wav")


def test_real_groq_sdk_transcription_object_parsing(monkeypatch):
    sdk_obj = Transcription.model_validate({
        "text": "Pay electricity bill before Friday.",
        "task": "transcribe",
        "language": "english",
        "duration": 2.75,
        "segments": [
            {
                "id": 0,
                "seek": 0,
                "start": 0.0,
                "end": 2.75,
                "text": "Pay electricity bill before Friday.",
                "tokens": [10, 20],
                "temperature": 0.0,
                "avg_logprob": -0.18,
                "compression_ratio": 1.05,
                "no_speech_prob": 0.005,
            }
        ],
        "x_groq": {"id": "req_sdk_987"},
    })
    _mock_groq_client(monkeypatch, response=sdk_obj)

    result = transcribe_audio(_sample_audio_bytes("m4a"), "bill.m4a")

    assert result["text"] == "Pay electricity bill before Friday."
    assert result["detected_language"] == "en"
    assert result["provider_metadata"]["duration_seconds"] == 2.75
    assert result["provider_metadata"]["segment_count"] == 1
    assert result["provider_metadata"]["request_id"] == "req_sdk_987"
    assert result["provider_metadata"]["confidence"] is None


@pytest.mark.parametrize(
    "bad_response",
    [
        None,
        "plain string instead of transcription object",
        {"unexpected": "payload"},
        {"text": ""},
        {"text": "   \n  "},
        {"text": "bad\x00text"},
        {"text": 12345},
        Transcription(text="   "),
        SimpleNamespace(text=None, language="en"),
        {"text": "ok", "language": 42},
        {"text": "ok", "language": "x" * 120},
        {"text": "ok", "language": "en\x00bad"},
        {"text": "ok", "duration": -1.5},
        {"text": "ok", "duration": float("nan")},
        {"text": "ok", "segments": "not_a_list"},
        {"text": "ok", "x_groq": "malformed"},
        {"text": "ok", "x_groq": {"id": 999}},
        {"text": "ok", "x_groq": {"id": "x" * 250}},
        Transcription.model_construct(text="ok", language=123),
        Transcription.model_construct(text="ok", duration="bad"),
        Transcription.model_construct(text=None, language="en"),
    ],
)
def test_empty_or_malformed_provider_response_raises_groq_service_error_not_pydantic(
    monkeypatch, bad_response
):
    _mock_groq_client(monkeypatch, response=bad_response)

    with pytest.raises(GroqServiceError):
        transcribe_audio(_sample_audio_bytes("wav"), "sample.wav")


def test_transcript_length_bounds_exact_and_oversized_rejected_without_truncation(monkeypatch):
    exact_text = "x" * MAX_TRANSCRIPT_LENGTH
    _mock_groq_client(
        monkeypatch,
        response=_make_transcription(text=exact_text, language="english"),
    )
    ok_res = transcribe_audio(_sample_audio_bytes("wav"), "long_ok.wav")
    assert len(ok_res["text"]) == MAX_TRANSCRIPT_LENGTH

    oversized_text = "y" * (MAX_TRANSCRIPT_LENGTH + 1)
    _mock_groq_client(
        monkeypatch,
        response=_make_transcription(text=oversized_text, language="english"),
    )
    with pytest.raises(GroqServiceError, match="maximum supported transcript length"):
        transcribe_audio(_sample_audio_bytes("wav"), "too_long_transcript.wav")


def test_no_forced_translation_enforced_on_endpoint_and_response_task(monkeypatch):
    fake_client = _mock_groq_client(
        monkeypatch,
        response={"text": "Translated text", "task": "translate", "language": "en"},
    )

    with pytest.raises(GroqServiceError, match="translated"):
        transcribe_audio(_sample_audio_bytes("m4a"), "speech.m4a", language="hi")

    fake_client.audio.translations.create.assert_not_called()
    fake_client.audio.transcriptions.create.assert_called_once()


def test_no_sensitive_data_or_pii_filename_logged_on_success_or_failure(monkeypatch, caplog):
    caplog.set_level(logging.DEBUG, logger=speech_to_text_service.__name__)

    secret_key = "gsk_SUPER_SECRET_KEY_VALUE_DO_NOT_LOG"
    private_transcript = "My private OTP is 987654 and vault password is AlphaBeta99"
    raw_audio = _sample_audio_bytes("wav") + b"RAW_AUDIO_SENSITIVE_BYTES_MARKER_12345"
    pii_filename = "/Users/JaneDoe/medical_passport_application_ssn_note.wav"

    fake_client = MagicMock()
    fake_client.audio.transcriptions.create.return_value = _make_transcription(
        text=private_transcript,
        language="en",
    )
    monkeypatch.setattr(groq_service, "client", fake_client)
    monkeypatch.setattr(groq_service, "GROQ_API_KEY", secret_key)
    monkeypatch.setenv("GROQ_API_KEY", secret_key)

    result = transcribe_audio(raw_audio, pii_filename, language="en")
    assert result["text"] == private_transcript
    assert result["filename"] == "medical_passport_application_ssn_note.wav"

    caplog.clear()
    fake_client.audio.transcriptions.create.side_effect = RuntimeError(
        f"Leak attempt {secret_key} {private_transcript} {pii_filename}"
    )
    with pytest.raises(GroqServiceError):
        transcribe_audio(raw_audio, pii_filename, language="en")

    fake_client.audio.transcriptions.create.side_effect = None
    transcribe_audio(raw_audio, pii_filename, language="en")

    combined_logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert secret_key not in combined_logs
    assert "987654" not in combined_logs
    assert "AlphaBeta99" not in combined_logs
    assert private_transcript not in combined_logs
    assert "RAW_AUDIO_SENSITIVE_BYTES_MARKER_12345" not in combined_logs
    assert "JaneDoe" not in combined_logs
    assert "passport" not in combined_logs
