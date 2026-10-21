#!/usr/bin/env python3
"""
mlx-stt — Metal-accelerated STT for the Mac node, drop-in for `speachesUrl`.

WHY: speaches' ASR backends are CPU-only on Apple Silicon (CTranslate2 has no
Metal backend; onnx-asr falls back to CPU even with CoreML offered). Measured on
this M4 Max: CPU faster-whisper large-v3 = 50.2 s for 135 s audio (2.7x RT).
mlx-whisper large-v3-turbo on Metal = 3.7 s (36.5x RT) — 13.6x faster.

DUAL ENGINE (21 Oct 2026): Parakeet TDT 0.6b v3 (NVIDIA transducer, MLX port) is
the primary engine; Whisper large-v3-turbo is the fallback. Measured on this
M4 Max, same clips: Parakeet is ~15x faster than Whisper-turbo-q4 (66 s note:
0.49 s / 134x RT vs 7.58 s / 9x RT), equal/better English accuracy (~6.3% vs
~7.4% WER on the Open ASR Leaderboard), and — being a transducer — emits blanks
over silence instead of looping/hallucinating. Its one limit is language
coverage: 25 European languages vs Whisper's 99. So Parakeet runs for European
languages; a request for anything outside that set, or a Parakeet error, falls
back to Whisper automatically.

    client ──► :8001 ─┬─ /v1/audio/transcriptions ─┬─ cohere   (primary,  Metal)
                      │                             ├─ parakeet (fallback, Metal)
                      │                             └─ whisper  (fallback, Metal)
                      └─ /v1/audio/speech ──────────── speaches :8000 (Kokoro)

THREE-TIER (21 Oct 2026): benchmarked on this M4 Max over 12 clean + 12 noisy
LibriSpeech clips, WER vs ground truth:
  Cohere Transcribe (int8)  clean 2.31%  noisy 4.95%  60x RT   <- most accurate
  Parakeet TDT 0.6b-v3      clean 2.97%  noisy 5.28%  95x RT   <- fastest
  Whisper large-v3-turbo-8b clean ~      noisy ~      ~        <- widest langs (99)
Cohere wins accuracy and still runs ~60x real time (a 1-minute note in ~1 s), so
it is primary. Parakeet is the fast fallback for European languages Cohere does
not cover (or if Cohere errors). Whisper is the final fallback for the long tail
of 99 languages. Routing is by request/default language; English stays on Cohere.
"""
import os, tempfile, time, logging
import httpx, mlx_whisper
from fastapi import FastAPI, UploadFile, File, Form, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response

# Whisper final-fallback model (99 languages, resilient on hard/non-European audio).
MODEL = os.environ.get("MLX_STT_MODEL", "mlx-community/whisper-large-v3-turbo")
# Parakeet fast-fallback model (transducer, 25 European languages + auto-detect).
PARAKEET_MODEL = os.environ.get("MLX_STT_PARAKEET_MODEL", "mlx-community/parakeet-tdt-0.6b-v3")
# Cohere Transcribe primary model (MLX int8 port; most accurate on clean audio).
COHERE_MODEL = os.environ.get("MLX_STT_COHERE_MODEL", "appautomaton/cohere-asr-mlx")
# FluidAudio CLI (CoreML/ANE Parakeet). Runs on the Neural Engine, NOT the GPU,
# so it leaves the whole Metal GPU free for a co-resident MLX LLM brain. This is
# what lets the full Wendy (brain + ears) run on one Mac without GPU contention.
# Empty => FluidAudio engine unavailable; routing skips its tier.
FLUIDAUDIO_CLI = os.environ.get(
    "MLX_STT_FLUIDAUDIO_CLI",
    os.path.expanduser("~/fluidaudio/FluidAudio/.build/out/Products/Release/fluidaudiocli"),
)
FLUIDAUDIO_MODEL = os.environ.get("MLX_STT_FLUIDAUDIO_MODEL", "v3")   # v2|v3|phonon2|unified|...
FLUIDAUDIO_UNITS = os.environ.get("MLX_STT_FLUIDAUDIO_UNITS", "ane")  # ane|gpu|cpu|all
# Engine selection (primary tier):
#   "cohere"     = Cohere primary + Parakeet/Whisper fallback (default, most accurate)
#   "fluidaudio" = FluidAudio ANE primary + Cohere/Parakeet/Whisper fallback
#                  (use when a co-resident LLM needs the GPU)
#   "parakeet"   = Parakeet-MLX primary + Whisper fallback
#   "whisper"    = Whisper only
ENGINE = os.environ.get("MLX_STT_ENGINE", "cohere").lower()
SPEACHES = os.environ.get("MLX_STT_SPEACHES", "http://localhost:8000").rstrip("/")
PORT = int(os.environ.get("MLX_STT_PORT", "8001"))
STT_LANGUAGE = os.environ.get("MLX_STT_LANGUAGE", "en") or None

# Cohere Transcribe 03-2026 covers these 14 languages (exact set reported by the
# runtime). A request outside this set is routed to Parakeet (if European) or
# Whisper. English stays on Cohere.
COHERE_LANGS = {
    "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
}
# Languages Parakeet TDT v3 supports (ISO 639-1); the European fast-fallback tier.
PARAKEET_LANGS = {
    "en", "es", "fr", "de", "it", "pt", "nl", "pl", "ru", "uk", "cs", "sk",
    "bg", "hr", "da", "fi", "el", "hu", "lt", "lv", "mt", "ro", "sl", "sv", "et",
}
# Parakeet chunks long audio internally; these match the parakeet-mlx CLI defaults.
PARAKEET_CHUNK_S = float(os.environ.get("MLX_STT_PARAKEET_CHUNK_S", "120"))
PARAKEET_OVERLAP_S = float(os.environ.get("MLX_STT_PARAKEET_OVERLAP_S", "15"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("mlx-stt")
app = FastAPI(title="mlx-stt")


# The primary engine's weights are held resident. Lower tiers load lazily on the
# first request that needs them so the uncommon paths don't cost RAM up front.
_parakeet = None
_cohere = None


def _get_parakeet():
    global _parakeet
    if _parakeet is None:
        from parakeet_mlx import from_pretrained
        t0 = time.time()
        _parakeet = from_pretrained(PARAKEET_MODEL)
        log.info("loaded parakeet %s in %.1fs", PARAKEET_MODEL, time.time() - t0)
    return _parakeet


def _get_cohere():
    global _cohere
    if _cohere is None:
        from mlx_speech.generation import CohereAsrModel
        from huggingface_hub import snapshot_download
        t0 = time.time()
        base = snapshot_download(COHERE_MODEL)
        _cohere = CohereAsrModel.from_path(os.path.join(base, "mlx-int8"))
        log.info("loaded cohere %s in %.1fs", COHERE_MODEL, time.time() - t0)
    return _cohere


def _warm_silence(engine: str) -> None:
    import numpy as np, soundfile as sf, tempfile as tf
    with tf.NamedTemporaryFile(suffix=".wav", delete=False) as fh:
        sf.write(fh.name, np.zeros(16000, dtype="float32"), 16000)
        try:
            if engine == "cohere":
                _transcribe_cohere(fh.name, "en")
            elif engine == "parakeet":
                _transcribe_parakeet(fh.name)
            elif engine == "fluidaudio":
                _transcribe_fluidaudio(fh.name, "en")
            else:
                mlx_whisper.transcribe(np.zeros(16000, dtype=np.float32), path_or_hf_repo=MODEL)
        except Exception:
            log.exception("%s warm failed", engine)
        finally:
            os.unlink(fh.name)


@app.on_event("startup")
def warm() -> None:
    """Load weights at boot. A cold first request otherwise reads as 'she's dead'.
    Warm the primary engine; lower-tier fallbacks warm lazily on first use."""
    t0 = time.time()
    primary = ENGINE if ENGINE in ("cohere", "parakeet", "whisper", "fluidaudio") else "cohere"
    if primary == "fluidaudio" and not _fluidaudio_available():
        log.error("fluidaudio CLI not found at %s; falling back to cohere primary", FLUIDAUDIO_CLI)
        primary = "cohere"
    _warm_silence(primary)
    _release()
    log.info("warm: %s primary ready in %.1fs (fallbacks lazy)", primary, time.time() - t0)


def _release() -> None:
    """Return MLX's freed scratch buffers to macOS. Without this, the peak working
    set of the last transcription stays resident, eating RAM the LLM brain needs."""
    import mlx.core as mx
    (getattr(mx, "clear_cache", None) or mx.metal.clear_cache)()


def _primary_model() -> str:
    return {
        "cohere": COHERE_MODEL,
        "parakeet": PARAKEET_MODEL,
        "fluidaudio": f"fluidaudio:{FLUIDAUDIO_MODEL}",
    }.get(ENGINE, MODEL)


@app.get("/health")
def health():
    # device reflects where the PRIMARY engine runs: ANE for fluidaudio (frees the
    # GPU for a co-resident LLM), Metal GPU for the MLX engines.
    device = "ane" if ENGINE == "fluidaudio" and _fluidaudio_available() else "metal"
    return {"ok": True, "engine": ENGINE, "primary": _primary_model(),
            "fallbacks": [COHERE_MODEL, PARAKEET_MODEL, MODEL],
            "device": device, "fluidaudio_available": _fluidaudio_available(),
            "tts_proxy": SPEACHES}


@app.get("/v1/models")
def models():
    ids = [_primary_model(), COHERE_MODEL, PARAKEET_MODEL, MODEL]
    seen = set()
    return {"object": "list", "data": [
        {"id": i, "object": "model", "owned_by": "mlx"}
        for i in ids if not (i in seen or seen.add(i))
    ]}


def _transcribe_whisper(tmp: str, language: str | None) -> str:
    # condition_on_previous_text=False: Whisper otherwise feeds each 30 s
    # window the previous window's text, so a near-silent tail at the end
    # of a long voice note snowballs into invented multilingual gibberish.
    # Measured on a 101 s + 25 s noise-tail clip: gibberish -> clean ending,
    # WER 17.6% -> 11.0%, 10.1 s -> 7.3 s.
    # Language is pinned (default en) so silent windows can't drift into
    # another language; a request's own `language` still wins.
    out = mlx_whisper.transcribe(
        tmp, path_or_hf_repo=MODEL, condition_on_previous_text=False,
        language=language or STT_LANGUAGE,
    )
    return (out.get("text") or "").strip()


def _transcribe_parakeet(tmp: str) -> str:
    # Parakeet is a transducer: it emits a blank over silence rather than
    # inventing text, so it doesn't loop/hallucinate the way Whisper's
    # autoregressive decoder can. It chunks long audio internally.
    r = _get_parakeet().transcribe(
        tmp, chunk_duration=PARAKEET_CHUNK_S, overlap_duration=PARAKEET_OVERLAP_S,
    )
    return (r.text or "").strip()


def _load_audio_16k(tmp: str):
    """Cohere's MLX runtime wants a mono float32 waveform at 16 kHz."""
    import numpy as np, soundfile as sf
    a, sr = sf.read(tmp, dtype="float32", always_2d=False)
    if getattr(a, "ndim", 1) > 1:
        a = a.mean(axis=1)
    if sr != 16000:
        n = int(round(len(a) * 16000 / sr))
        a = np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), a).astype("float32")
        sr = 16000
    return a, sr


def _transcribe_cohere(tmp: str, language: str | None) -> str:
    a, sr = _load_audio_16k(tmp)
    r = _get_cohere().transcribe(a, sample_rate=sr, language=language or STT_LANGUAGE or "en")
    return (getattr(r, "text", None) or "").strip()


def _fluidaudio_available() -> bool:
    return bool(FLUIDAUDIO_CLI) and os.path.exists(FLUIDAUDIO_CLI)


def _transcribe_fluidaudio(tmp: str, language: str | None) -> str:
    # FluidAudio runs Parakeet on the Apple Neural Engine (ANE) via CoreML — a
    # separate accelerator from the Metal GPU. Invoked as a one-shot CLI
    # (~0.19 s incl. spawn + warm model load). The last non-empty stdout line is
    # the transcript.
    import subprocess
    out = subprocess.run(
        [FLUIDAUDIO_CLI, "transcribe", tmp,
         "--model-version", FLUIDAUDIO_MODEL,
         "--encoder-compute-units", FLUIDAUDIO_UNITS,
         "--language", (language or STT_LANGUAGE or "en")],
        capture_output=True, text=True, timeout=180,
    )
    if out.returncode != 0:
        raise RuntimeError(f"fluidaudio cli rc={out.returncode}: {out.stderr[:200]}")
    lines = [l for l in out.stdout.splitlines() if l.strip()]
    if not lines:
        raise RuntimeError("fluidaudio produced no output")
    return lines[-1].strip()


def _pick_tiers(lang: str | None) -> list[str]:
    """Ordered engine tiers to try for this language. English and Cohere's 14
    languages start on the primary engine; European-only languages fall to
    Parakeet; everything else to Whisper. Each tier falls through on error.
    FluidAudio (ANE) is primary only when explicitly selected, since it frees the
    GPU for a co-resident LLM; it covers Parakeet's language set."""
    if ENGINE == "whisper":
        return ["whisper"]
    if ENGINE == "parakeet":
        tiers = ["parakeet", "whisper"]
    elif ENGINE == "fluidaudio":
        tiers = []
        if _fluidaudio_available() and (lang is None or lang in PARAKEET_LANGS):
            tiers.append("fluidaudio")
        if lang is None or lang in COHERE_LANGS:
            tiers.append("cohere")
        if lang is None or lang in PARAKEET_LANGS:
            tiers.append("parakeet")
        tiers.append("whisper")
    else:  # cohere (default)
        tiers = []
        if lang is None or lang in COHERE_LANGS:
            tiers.append("cohere")
        if lang is None or lang in PARAKEET_LANGS:
            tiers.append("parakeet")
        tiers.append("whisper")
    # de-dup preserving order
    seen = set()
    return [t for t in tiers if not (t in seen or seen.add(t))]


_TIER_FN = {
    "cohere": lambda tmp, lang: _transcribe_cohere(tmp, lang),
    "parakeet": lambda tmp, lang: _transcribe_parakeet(tmp),
    "whisper": lambda tmp, lang: _transcribe_whisper(tmp, lang),
    "fluidaudio": lambda tmp, lang: _transcribe_fluidaudio(tmp, lang),
}


@app.post("/v1/audio/transcriptions")
async def transcribe(
    file: UploadFile = File(...),
    model: str = Form(default=COHERE_MODEL),
    response_format: str = Form(default="json"),
    language: str | None = Form(default=None),
):
    raw = await file.read()
    suffix = os.path.splitext(file.filename or "a.wav")[1] or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as fh:
        fh.write(raw)
        tmp = fh.name
    lang = (language or STT_LANGUAGE or "").lower() or None
    tiers = _pick_tiers(lang)
    try:
        t0 = time.time()
        text = None
        engine_used = tiers[-1]
        for i, tier in enumerate(tiers):
            try:
                text = _TIER_FN[tier](tmp, language)
                engine_used = tier if i == 0 else f"{tier}(fallback)"
                break
            except Exception:
                # Fall through to the next tier rather than erroring, unless this
                # was the last tier (then the outer handler reports it).
                if i == len(tiers) - 1:
                    raise
                log.exception("%s failed, falling back to %s", tier, tiers[i + 1])
        log.info("stt [%s] %d bytes -> %d chars in %.2fs",
                 engine_used, len(raw), len(text or ""), time.time() - t0)
    except Exception as e:  # never 500 silently: the sidecar surfaces this to the user
        log.exception("stt failed")
        return JSONResponse({"error": {"message": str(e)}}, status_code=500)
    finally:
        os.unlink(tmp)
        _release()
    if response_format == "text":
        return PlainTextResponse(text)
    return {"text": text, "languages": None, "logprobs": None, "usage": None}


# ── speaches on demand ─────────────────────────────────────────────────────
# speaches (Kokoro TTS) costs ~0.5–1 GB of RAM the LLM brain could use for
# context. On a standby node TTS is rare, so speaches is started by the first
# TTS request (launchd unit wendy.speaches, RunAtLoad/KeepAlive off) and
# stopped after TTS_IDLE_S without TTS traffic.
import asyncio, subprocess
SPEACHES_UNIT = f"gui/{os.getuid()}/wendy.speaches"
TTS_IDLE_S = int(os.environ.get("MLX_STT_TTS_IDLE_S", "600"))
_last_tts = 0.0
_speaches_lock = asyncio.Lock()


async def _speaches_up() -> bool:
    try:
        async with httpx.AsyncClient(timeout=2) as c:
            return (await c.get(f"{SPEACHES}/health")).status_code == 200
    except Exception:
        return False


async def _ensure_speaches() -> bool:
    async with _speaches_lock:
        if await _speaches_up():
            return True
        t0 = time.time()
        subprocess.run(["launchctl", "kickstart", SPEACHES_UNIT], capture_output=True)
        for _ in range(120):
            if await _speaches_up():
                log.info("speaches started on demand in %.1fs", time.time() - t0)
                return True
            await asyncio.sleep(0.5)
        log.error("speaches failed to start within 60s")
        return False


async def _idle_reaper() -> None:
    while True:
        await asyncio.sleep(60)
        if _last_tts and time.time() - _last_tts > TTS_IDLE_S and await _speaches_up():
            subprocess.run(["launchctl", "kill", "TERM", SPEACHES_UNIT], capture_output=True)
            log.info("speaches stopped after %ds idle", TTS_IDLE_S)


@app.on_event("startup")
async def _start_reaper() -> None:
    asyncio.create_task(_idle_reaper())


@app.api_route("/v1/audio/speech", methods=["POST"])
async def speech(request: Request):
    """Kokoro TTS lives in speaches; forward verbatim so one base URL serves both.
    Starts speaches on demand if it isn't running."""
    global _last_tts
    _last_tts = time.time()
    body = await request.body()
    hdrs = {k: v for k, v in request.headers.items() if k.lower() == "content-type"}
    if not await _ensure_speaches():
        return JSONResponse({"error": {"message": "TTS backend (speaches) failed to start"}}, status_code=503)
    async with httpx.AsyncClient(timeout=300) as c:
        r = await c.post(f"{SPEACHES}/v1/audio/speech", content=body, headers=hdrs)
    _last_tts = time.time()
    return Response(content=r.content, status_code=r.status_code,
                    media_type=r.headers.get("content-type", "audio/wav"))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="info")
