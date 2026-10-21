#!/usr/bin/env python3
"""
mlx-stt — Metal-accelerated STT for the Mac node, drop-in for `speachesUrl`.

WHY: speaches' ASR backends are CPU-only on Apple Silicon (CTranslate2 has no
Metal backend; onnx-asr falls back to CPU even with CoreML offered). Measured on
this M4 Max: CPU faster-whisper large-v3 = 50.2 s for 135 s audio (2.7x RT).
mlx-whisper large-v3-turbo on Metal = 3.7 s (36.5x RT) — 13.6x faster.

    client ──► :8001 ─┬─ /v1/audio/transcriptions ─┬─ fluidaudio (ANE)    brain up
                      │                             ├─ cohere     (Metal)  brain down
                      │                             ├─ parakeet   (Metal)  fallback
                      │                             └─ whisper    (Metal)  fallback
                      └─ /v1/audio/speech ──────────── speaches :8000 (Kokoro)

ENGINES (benchmarked on this M4 Max, 21 Oct 2026; 12 clean + 12 noisy LibriSpeech
clips, WER vs ground truth; speeds on real 30 s / 120 s notes):
  Cohere Transcribe (int8)  clean 2.31%  noisy 4.95%  ~65x RT     <- most accurate
  Parakeet TDT 0.6b-v3      clean 2.97%  noisy 5.28%  ~120x RT    <- fastest on GPU
  FluidAudio v3 (ANE)       clean 3.30%  noisy 5.28%  70-213x RT  <- off the GPU
  Whisper large-v3-turbo-q4 widest languages (99), ~11x RT        <- long tail

AUTO (default): the brain (MTPLX on :8080) runs on the GPU. Cohere transcribing
during brain decode cost the brain -31% tok/s and doubled Cohere's own latency;
FluidAudio on the Neural Engine cost -14% and was unaffected. So while the brain
is listening STT runs on FluidAudio, and while it is down STT runs on Cohere.
Each tier falls through on error or unsupported language (Cohere 14 langs ->
Parakeet 25 -> Whisper 99).
"""
import os, tempfile, time, logging, threading
import httpx, mlx_whisper
from fastapi import FastAPI, UploadFile, File, Form, Request
from fastapi.concurrency import run_in_threadpool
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
#   "auto"       = per request: FluidAudio (ANE) while the LLM brain is up, Cohere
#                  (GPU) while it is down (default). Measured on the M4 Max: Cohere
#                  looping during brain decode costs the brain -31% tok/s and doubles
#                  its own latency; FluidAudio costs -14% and is unaffected.
#   "cohere"     = Cohere primary + Parakeet/Whisper fallback (most accurate)
#   "fluidaudio" = FluidAudio ANE primary + Cohere/Parakeet/Whisper fallback
#   "parakeet"   = Parakeet-MLX primary + Whisper fallback
#   "whisper"    = Whisper only
ENGINE = os.environ.get("MLX_STT_ENGINE", "auto").lower()
# Brain endpoint probed by "auto" (TCP connect only; result cached briefly).
BRAIN_HOST = os.environ.get("MLX_STT_BRAIN_HOST", "127.0.0.1")
BRAIN_PORT = int(os.environ.get("MLX_STT_BRAIN_PORT", "8080"))
BRAIN_PROBE_TTL_S = float(os.environ.get("MLX_STT_BRAIN_PROBE_TTL_S", "2"))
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
    Warm the primary engine(s); lower-tier fallbacks warm lazily on first use.
    "auto" warms both of its primaries so a brain coming up never meets a cold ear."""
    t0 = time.time()
    if ENGINE == "auto":
        primaries = ["cohere"] + (["fluidaudio"] if _fluidaudio_available() else [])
    else:
        primaries = [ENGINE if ENGINE in ("cohere", "parakeet", "whisper", "fluidaudio") else "cohere"]
    if primaries == ["fluidaudio"] and not _fluidaudio_available():
        log.error("fluidaudio CLI not found at %s; falling back to cohere primary", FLUIDAUDIO_CLI)
        primaries = ["cohere"]
    for p in primaries:
        _warm_silence(p)
    _release()
    log.info("warm: %s ready in %.1fs (fallbacks lazy)", "+".join(primaries), time.time() - t0)


def _release() -> None:
    """Return MLX's freed scratch buffers to macOS. Without this, the peak working
    set of the last transcription stays resident, eating RAM the LLM brain needs."""
    import mlx.core as mx
    (getattr(mx, "clear_cache", None) or mx.metal.clear_cache)()


_brain_probe = (0.0, False)  # (checked_at, up)


def _brain_up() -> bool:
    """Is the LLM brain listening? A bare TCP connect (~0.1 ms on loopback), cached
    for BRAIN_PROBE_TTL_S so bursts of requests don't re-probe."""
    global _brain_probe
    now = time.monotonic()
    if now - _brain_probe[0] < BRAIN_PROBE_TTL_S:
        return _brain_probe[1]
    import socket
    try:
        with socket.create_connection((BRAIN_HOST, BRAIN_PORT), timeout=0.05):
            up = True
    except OSError:
        up = False
    _brain_probe = (now, up)
    return up


def _effective_engine() -> str:
    """The concrete primary for this request. "auto" moves STT onto the Neural
    Engine while the brain owns the GPU, and back onto Cohere when it is gone."""
    if ENGINE != "auto":
        return ENGINE
    return "fluidaudio" if (_fluidaudio_available() and _brain_up()) else "cohere"


def _primary_model(engine: str | None = None) -> str:
    return {
        "cohere": COHERE_MODEL,
        "parakeet": PARAKEET_MODEL,
        "fluidaudio": f"fluidaudio:{FLUIDAUDIO_MODEL}",
    }.get(engine or _effective_engine(), MODEL)


@app.get("/health")
def health():
    # active/device reflect where STT would run *right now*: ANE for fluidaudio
    # (frees the GPU for a co-resident LLM), Metal GPU for the MLX engines.
    active = _effective_engine()
    return {"ok": True, "engine": ENGINE, "active": active, "primary": _primary_model(active),
            "brain_up": _brain_up() if ENGINE == "auto" else None,
            "fallbacks": [COHERE_MODEL, PARAKEET_MODEL, MODEL],
            "device": "ane" if active == "fluidaudio" else "metal",
            "fluidaudio_available": _fluidaudio_available(),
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
    """Cohere's MLX runtime wants a mono float32 waveform at 16 kHz.

    Kimaki hands us 48 kHz PCM WAV (it decodes Discord Opus itself), so every
    real note is resampled here. Use soxr HQ, a proper anti-aliased resampler:
    plain np.interp folds 8-24 kHz content back into the speech band. Measured
    on 48 kHz Opus LibriSpeech: WER 2.31% -> 1.98%, and 3.5x faster."""
    import soundfile as sf, soxr
    a, sr = sf.read(tmp, dtype="float32", always_2d=False)
    if getattr(a, "ndim", 1) > 1:
        a = a.mean(axis=1)
    if sr != 16000:
        a = soxr.resample(a, sr, 16000, quality="HQ").astype("float32")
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
        # The CLI exits 0 even on failure (e.g. unreadable audio), so stderr is the
        # only signal: empty stderr + no transcript = silence, not an error.
        if out.stderr.strip():
            raise RuntimeError(f"fluidaudio failed: {out.stderr.strip()[-200:]}")
        return ""
    return lines[-1].strip()


def _pick_tiers(lang: str | None) -> list[str]:
    """Ordered engine tiers to try for this language. English and Cohere's 14
    languages start on the primary engine; European-only languages fall to
    Parakeet; everything else to Whisper. Each tier falls through on error.
    FluidAudio (ANE) is primary when selected, or under "auto" while the brain is
    up, since it frees the GPU for the LLM; it covers Parakeet's language set."""
    engine = _effective_engine()
    if engine == "whisper":
        return ["whisper"]
    if engine == "parakeet":
        tiers = ["parakeet", "whisper"]
    elif engine == "fluidaudio":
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


def _sniff_suffix(raw: bytes) -> str | None:
    """File extension from the audio's magic bytes. Clients mislabel uploads
    (Wendy's server always sends `voice.ogg`, while Kimaki 1.2 delivers WAV).
    Cohere/Parakeet sniff content themselves, but FluidAudio's AVFoundation
    reader trusts the extension and rejects WAV-in-.ogg ('dta?')."""
    h = raw[:16]
    if h[:4] == b"RIFF" and h[8:12] == b"WAVE":
        return ".wav"
    if h[:4] == b"OggS":
        return ".ogg"
    if h[:4] == b"fLaC":
        return ".flac"
    if h[4:8] == b"ftyp":
        return ".m4a"
    if h[:4] == b"\x1a\x45\xdf\xa3":
        return ".webm"
    if h[:3] == b"ID3" or (len(h) > 1 and h[0] == 0xFF and (h[1] & 0xE0) == 0xE0):
        return ".mp3"
    return None


# MLX engines are not safe to run concurrently, and inference is blocking. It runs
# in a worker thread behind this lock so the event loop stays free: TTS proxying
# and /health keep answering while a long note transcribes.
_stt_lock = threading.Lock()


def _run_tiers(tmp: str, language: str | None, tiers: list[str]) -> tuple[str, str]:
    with _stt_lock:
        try:
            for i, tier in enumerate(tiers):
                try:
                    return _TIER_FN[tier](tmp, language), (tier if i == 0 else f"{tier}(fallback)")
                except Exception:
                    # Fall through to the next tier rather than erroring, unless this
                    # was the last tier (then the caller reports it).
                    if i == len(tiers) - 1:
                        raise
                    log.exception("%s failed, falling back to %s", tier, tiers[i + 1])
            raise RuntimeError("no STT tier available")
        finally:
            _release()


@app.post("/v1/audio/transcriptions")
async def transcribe(
    file: UploadFile = File(...),
    model: str = Form(default=COHERE_MODEL),
    response_format: str = Form(default="json"),
    language: str | None = Form(default=None),
):
    raw = await file.read()
    suffix = _sniff_suffix(raw) or os.path.splitext(file.filename or "a.wav")[1] or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as fh:
        fh.write(raw)
        tmp = fh.name
    lang = (language or STT_LANGUAGE or "").lower() or None
    tiers = _pick_tiers(lang)
    try:
        t0 = time.time()
        text, engine_used = await run_in_threadpool(_run_tiers, tmp, language, tiers)
        log.info("stt [%s] %d bytes -> %d chars in %.2fs",
                 engine_used, len(raw), len(text or ""), time.time() - t0)
    except Exception as e:  # never 500 silently: the sidecar surfaces this to the user
        log.exception("stt failed")
        return JSONResponse({"error": {"message": str(e)}}, status_code=500)
    finally:
        os.unlink(tmp)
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
