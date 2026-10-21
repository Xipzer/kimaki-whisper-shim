# mlx-stt — Metal/ANE STT sidecar for Apple Silicon

An OpenAI-compatible `/v1/audio/transcriptions` server for Apple Silicon that runs
the **benchmarked-best** local ASR engines and proxies TTS to speaches. It owns
one base URL for both STT and TTS, so it is a drop-in for the shim's
`WHISPER_BASE_URL` (point it at `http://localhost:8001/v1`).

See [../../docs/benchmarks-apple-silicon.md](../../docs/benchmarks-apple-silicon.md)
for the numbers and [../../docs/full-wendy-one-mac.md](../../docs/full-wendy-one-mac.md)
for running brain + ears on one Mac.

## Engines (multi-tier, automatic fallback)

| `MLX_STT_ENGINE` | Primary | Accelerator | Use when |
|---|---|---|---|
| **`auto`** (default) | FluidAudio while the brain is up, Cohere while it is down | ANE / GPU | Always — picks per request |
| `cohere` | Cohere Transcribe int8 | GPU | Force max accuracy (2.31% WER) |
| `fluidaudio` | FluidAudio Parakeet | **ANE** | Force STT off the GPU |
| `parakeet` | Parakeet-MLX v3 | GPU | Max MLX throughput |
| `whisper` | Whisper turbo-q4 | GPU | Widest language coverage |

Each tier falls through to the next on error or unsupported language
(Cohere 14 langs → Parakeet 25 → Whisper 99).

### How `auto` decides

Per request, a bare TCP connect to the brain (`127.0.0.1:8080`, ~0.08 ms, cached
2 s). Brain listening → FluidAudio on the Neural Engine; otherwise Cohere on the
GPU. Measured on an M4 Max with Qwen3.8-27B decoding:

| STT engine running during brain decode | Brain speed | STT latency (30 s note) |
|---|---|---|
| none | 25.1 tok/s | — |
| Cohere (GPU) | 17.3 tok/s (−31%) | 0.46 → 0.93 s (2×) |
| FluidAudio (ANE) | 21.7 tok/s (−14%) | 0.45 s (unchanged) |

So you get Cohere's accuracy when the GPU is idle, and no GPU contention when the
brain is thinking. Both primaries are warmed at boot.

## Behaviour worth knowing

- **Format sniffing.** The upload's format is taken from its magic bytes, not its
  filename. Clients mislabel audio (Wendy forwards Kimaki's WAV as `voice.ogg`),
  and FluidAudio's AVFoundation reader trusts the extension.
- **Anti-aliased resampling.** Kimaki delivers 48 kHz PCM WAV; Cohere needs 16 kHz.
  Resampling uses soxr HQ (measured WER 2.31% → 1.98% vs naive `np.interp`, and
  faster).
- **Non-blocking.** Inference runs in a worker thread behind a lock, so `/health`
  and TTS proxying keep answering during a long transcription (measured: `/health`
  2 ms and TTS 0.42 s while a 120 s note transcribes).
- **Silence.** FluidAudio returns empty text for silent audio. Its CLI exits 0 even
  on failure, so stderr is treated as the error signal.
- **TTS is lazy.** `/v1/audio/speech` starts speaches (Kokoro) on demand and stops
  it after `MLX_STT_TTS_IDLE_S` (600 s) idle. The first sentence after a reap waits
  for the cold start (~10–13 s).

## Setup

```bash
# Python 3.13 (required by the Cohere runtime)
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# FluidAudio (ANE) is needed for auto's brain-up path — build it once:
#   see ../../docs/benchmarks-fluidaudio-build.md
```

Run under launchd (`RunAtLoad`/`KeepAlive`) so it stays warm and survives reboots.
Set `MLX_STT_SPEACHES` to your speaches/Kokoro TTS URL.

## Switching engines

```bash
./engine.sh              # show configured engine, active engine, brain state
./engine.sh auto         # default: decide per request
./engine.sh cohere       # pin an engine (cohere|fluidaudio|parakeet|whisper)
```

## Environment

| Var | Default | Notes |
|---|---|---|
| `MLX_STT_ENGINE` | `auto` | `auto` \| `cohere` \| `fluidaudio` \| `parakeet` \| `whisper` |
| `MLX_STT_BRAIN_HOST` / `MLX_STT_BRAIN_PORT` | `127.0.0.1` / `8080` | Brain endpoint probed by `auto` |
| `MLX_STT_BRAIN_PROBE_TTL_S` | `2` | Cache the probe result this long |
| `MLX_STT_PORT` | `8001` | Listen port |
| `MLX_STT_LANGUAGE` | `en` | Default language; a request's own `language` wins |
| `MLX_STT_SPEACHES` | `http://localhost:8000` | TTS backend to proxy `/v1/audio/speech` |
| `MLX_STT_TTS_IDLE_S` | `600` | Stop speaches after this long without TTS |
| `MLX_STT_COHERE_MODEL` | `appautomaton/cohere-asr-mlx` | Cohere int8 MLX port |
| `MLX_STT_PARAKEET_MODEL` | `mlx-community/parakeet-tdt-0.6b-v3` | Parakeet tier |
| `MLX_STT_MODEL` | `mlx-community/whisper-large-v3-turbo` | Whisper fallback; repo must ship `weights.safetensors` or `weights.npz` (use `-q4`; the `-8bit` repo's `model.safetensors` is not loadable) |
| `MLX_STT_FLUIDAUDIO_CLI` | `~/fluidaudio/.../fluidaudiocli` | FluidAudio CLI path |
| `MLX_STT_FLUIDAUDIO_MODEL` | `v3` | FluidAudio model version |
| `MLX_STT_FLUIDAUDIO_UNITS` | `ane` | `ane` \| `gpu` \| `cpu` \| `all` |
</content>
