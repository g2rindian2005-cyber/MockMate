"""MockMate real AI voice (Priya) — Gemini native text-to-speech.

Uses the same GEMINI_API_KEY (or GOOGLE_API_KEY) environment variable as
the interview brain. The key is only sent in the x-goog-api-key header to
Google — never hardcoded, never logged, never returned to the frontend.

Gemini TTS returns base64 raw PCM (16-bit, 24 kHz, mono); we wrap it in a
WAV container so browsers can play it directly with an <audio> element.
If no key is configured or the API fails, TTSUnavailable is raised and the
frontend falls back to the browser's built-in speechSynthesis voice.
"""
import base64
import hashlib
import io
import os
import re
import wave
from collections import OrderedDict

import httpx

GEMINI_TTS_URL = ("https://generativelanguage.googleapis.com/v1beta/models/"
                  "{model}:generateContent")
DEFAULT_TTS_MODEL = "gemini-3.8-flash-tts"
# Older TTS preview kept only as a 404 fallback (retiring ~Dec 18, 2026).
FALLBACK_TTS_MODEL = "gemini-2.5-flash-preview-tts"
MAX_TEXT_CHARS = 1200
CACHE_MAX = 32

# Female prebuilt Gemini voices offered in the UI (name -> friendly label).
VOICES = {
    "Kore": "Kore — Firm & confident",
    "Aoede": "Aoede — Breezy & friendly",
    "Leda": "Leda — Youthful & cheerful",
    "Zephyr": "Zephyr — Bright & energetic",
    "Callirrhoe": "Callirrhoe — Easy-going & relaxed",
    "Sulafat": "Sulafat — Warm & sweet",
}
DEFAULT_VOICE = "Aoede"


class TTSUnavailable(Exception):
    """No key configured, or the TTS API failed — use browser voice."""


_cache = OrderedDict()  # sha256(text|voice|speed|model) -> wav bytes


def api_key():
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""


def tts_model():
    return os.environ.get("GEMINI_TTS_MODEL", DEFAULT_TTS_MODEL)


def tts_models():
    """Configured/default TTS model first, then fallbacks (deduped)."""
    models = [tts_model()]
    for fallback in (DEFAULT_TTS_MODEL, FALLBACK_TTS_MODEL):
        if fallback not in models:
            models.append(fallback)
    return models


def default_voice():
    v = os.environ.get("GEMINI_TTS_VOICE", DEFAULT_VOICE)
    return v if v in VOICES else DEFAULT_VOICE


def status():
    return {"real_voice_available": bool(api_key()),
            "tts_model": tts_model(),
            "tts_voices": [{"name": n, "label": label}
                           for n, label in VOICES.items()],
            "tts_default_voice": default_voice()}


def _truncate(text):
    text = " ".join(str(text or "").split())
    if len(text) <= MAX_TEXT_CHARS:
        return text
    cut = text[:MAX_TEXT_CHARS]
    # Prefer ending at a sentence boundary, then a word boundary.
    for sep in (". ", "! ", "? "):
        idx = cut.rfind(sep)
        if idx > MAX_TEXT_CHARS // 2:
            return cut[:idx + 1].strip()
    return cut.rsplit(" ", 1)[0].strip()


def _style_instruction(speed, language):
    pace = ("Speak slowly and clearly, with gentle pauses between "
            "sentences, so a fresher can follow every word."
            if speed == "slow" else
            "Speak at a natural, relaxed conversational pace.")
    lang = ("The text mixes Hindi (Hinglish) and English — pronounce the "
            "Hindi words naturally, like an Indian speaker would."
            if language == "Hinglish" else
            "Use a clear Indian English accent.")
    return ("Say the following in a warm, cheerful, slightly playful young "
            "Indian woman's voice, with a smiling tone and natural human "
            f"expression — like a friendly interviewer, never robotic. "
            f"{pace} {lang} Read only the text after the colon, exactly as "
            f"written:\n")


def pcm_to_wav(pcm, sample_rate=24000, channels=1, sample_width=2):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


def _parse_tts_response(payload):
    """Extract (pcm_bytes, sample_rate) from a Gemini TTS response."""
    candidates = payload.get("candidates") or []
    if not candidates:
        raise TTSUnavailable("Real AI voice returned no audio.")
    parts = (candidates[0].get("content") or {}).get("parts") or []
    for part in parts:
        inline = part.get("inlineData") or part.get("inline_data") or {}
        data = inline.get("data")
        if data:
            mime = inline.get("mimeType") or inline.get("mime_type") or ""
            m = re.search(r"rate=(\d+)", mime)
            rate = int(m.group(1)) if m else 24000
            try:
                pcm = base64.b64decode(data)
            except Exception:
                raise TTSUnavailable("Real AI voice returned invalid audio.")
            if not pcm:
                raise TTSUnavailable("Real AI voice returned empty audio.")
            return pcm, rate
    raise TTSUnavailable("Real AI voice returned no audio.")


def synthesize(text, voice=None, speed="normal", language="English",
               timeout=30):
    """Return WAV bytes for `text` spoken by `voice`.

    Raises ValueError for an unknown voice / empty text, and
    TTSUnavailable when no key is set or the API call fails.
    """
    voice = voice or default_voice()
    if voice not in VOICES:
        raise ValueError("Unknown voice. Choose one of: "
                         + ", ".join(VOICES))
    text = _truncate(text)
    if not text:
        raise ValueError("Nothing to speak.")
    speed = "slow" if speed == "slow" else "normal"
    language = "Hinglish" if language == "Hinglish" else "English"

    cache_key = hashlib.sha256(
        f"{tts_model()}|{voice}|{speed}|{language}|{text}".encode()
    ).hexdigest()
    if cache_key in _cache:
        _cache.move_to_end(cache_key)
        return _cache[cache_key]

    key = api_key()
    if not key:
        raise TTSUnavailable("Real AI voice is not configured.")

    body = {
        "contents": [{"parts": [{"text": _style_instruction(speed, language)
                                          + text}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {
                    "prebuiltVoiceConfig": {"voiceName": voice}}},
        },
    }
    payload = None
    for model in tts_models():
        try:
            resp = httpx.post(GEMINI_TTS_URL.format(model=model),
                              json=body,
                              headers={"x-goog-api-key": key,
                                       "Content-Type": "application/json"},
                              timeout=timeout)
            resp.raise_for_status()
            payload = resp.json()
            break
        except httpx.HTTPStatusError as exc:
            # Retired/renamed model -> try the next TTS model. Other
            # errors (quota, auth) will fail everywhere: stop here.
            if exc.response is not None and exc.response.status_code == 404:
                continue
            raise TTSUnavailable("Real AI voice is unavailable right now.")
        except Exception:
            # Never surface provider errors (or anything key-adjacent) —
            # the frontend just falls back to the browser voice.
            raise TTSUnavailable("Real AI voice is unavailable right now.")
    if payload is None:
        raise TTSUnavailable("Real AI voice is unavailable right now.")

    pcm, rate = _parse_tts_response(payload)
    wav = pcm_to_wav(pcm, sample_rate=rate)
    _cache[cache_key] = wav
    while len(_cache) > CACHE_MAX:
        _cache.popitem(last=False)
    return wav
