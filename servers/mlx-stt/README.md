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
| `cohere` (default) | Cohere Transcribe int8 | GPU | STT-only machine — most accurate (2.31% WER) |
| `fluidaudio` | FluidAudio Parakeet | **ANE** | A local LLM needs the GPU (full Wendy) |
| `parakeet` | Parakeet-MLX v3 | GPU | Max MLX throughput (95× RT) |
| `whisper` | Whisper turbo-q4 | GPU | Widest language coverage |

Each tier falls through to the next on error or unsupported language
(Cohere 14 langs → Parakeet 25 → Whisper 99).

## Setup

```bash
# Python 3.13 (required by the Cohere runtime)
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# FluidAudio (ANE) is optional — build it only for full-Wendy mode:
#   see ../../docs/benchmarks-fluidaudio-build.md
```

Run under launchd (`RunAtLoad`/`KeepAlive`) so it stays warm and survives reboots;
the server loads the primary engine at boot and runs a silent warm pass. Point
`MLX_STT_PORT` (default 8001) and set `MLX_STT_SPEACHES` to your speaches/Kokoro
TTS URL.

## Switching engines

```bash
./engine.sh              # show current engine + live device
./engine.sh fluidaudio   # full-Wendy mode (STT on ANE, GPU free for the LLM)
./engine.sh cohere       # most accurate (STT on GPU)
```

## Environment

| Var | Default | Notes |
|---|---|---|
| `MLX_STT_ENGINE` | `cohere` | `cohere` \| `fluidaudio` \| `parakeet` \| `whisper` |
| `MLX_STT_PORT` | `8001` | Listen port |
| `MLX_STT_LANGUAGE` | `en` | Default language; a request's own `language` wins |
| `MLX_STT_SPEACHES` | `http://localhost:8000` | TTS backend to proxy `/v1/audio/speech` |
| `MLX_STT_COHERE_MODEL` | `appautomaton/cohere-asr-mlx` | Cohere int8 MLX port |
| `MLX_STT_PARAKEET_MODEL` | `mlx-community/parakeet-tdt-0.6b-v3` | Parakeet fast tier |
| `MLX_STT_MODEL` | `mlx-community/whisper-large-v3-turbo-q4` | Whisper fallback (must ship `weights.npz`) |
| `MLX_STT_FLUIDAUDIO_CLI` | `~/fluidaudio/.../fluidaudiocli` | FluidAudio CLI path |
| `MLX_STT_FLUIDAUDIO_MODEL` | `v3` | FluidAudio model version |
| `MLX_STT_FLUIDAUDIO_UNITS` | `ane` | `ane` \| `gpu` \| `cpu` \| `all` |
</content>
