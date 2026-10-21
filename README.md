# Kimaki Whisper Shim

Local, free, GPU/ANE-accelerated **voice-note transcription for Kimaki** — replaces
the paid Gemini/OpenAI cloud transcription with a self-hosted ASR backend,
**without patching Kimaki**. Point one environment variable at the shim and your
Discord voice notes are transcribed on your own hardware.

The project started as a thin Whisper proxy and has grown into a **benchmark-driven,
multi-engine local ASR stack** — with a dedicated Apple Silicon path that runs on
the Metal GPU *or* the Neural Engine. See [Project direction](#project-direction)
for the roadmap and where it's heading.

## Why this exists

Kimaki transcribes Discord voice notes by sending an OpenAI/Gemini **chat
completion** that contains a text prompt + an audio file part, and forces the
model to call a `transcriptionResult` tool. A plain ASR server (which speaks
`/v1/audio/transcriptions`) can't answer that request shape.

This shim bridges the gap: it **impersonates the OpenAI chat endpoint**, extracts
the audio, forwards it to a local transcription backend, and returns the result
wrapped as the exact `transcriptionResult` tool call Kimaki expects. No Kimaki
source changes — just set `OPENAI_BASE_URL` (and an `sk-` key).

```
Discord voice note (.ogg)
      │
      ▼
Kimaki  --(OPENAI_BASE_URL=http://localhost:7070/v1)-->  SHIM (Bun, :7070)
                                                            │  extract audio part
                                                /v1/audio/transcriptions
                                                            ▼
                                            ASR backend (:8000 / :8001)
                                  speaches · whisper.cpp · mlx-stt (Cohere/Parakeet/FluidAudio)
      ◄── transcriptionResult tool call ──────────────────┘
```

## Two moving parts

| Piece | Port | Role |
|---|---|---|
| **This shim** (Bun/TypeScript) | 7070 | Protocol translation + rule-based queue/agent detection. Hardware-agnostic; never changes between backends. |
| **An ASR backend** | 8000 / 8001 | Any OpenAI-compatible `/v1/audio/transcriptions` server |

The shim is stable and done. **All the evolution is in the backend** — pick the
one for your hardware:

| Backend | Best for | Guide |
|---|---|---|
| **mlx-stt** (Cohere / Parakeet / FluidAudio / Whisper) | **Apple Silicon — current recommended stack** | [servers/mlx-stt](servers/mlx-stt/README.md) · [benchmarks](docs/benchmarks-apple-silicon.md) |
| **speaches** (faster-whisper) | NVIDIA / CUDA (Linux, WSL2) | [below](#quick-start-nvidia--speaches) |
| **whisper.cpp** server | Apple Silicon (simplest Metal), or CPU | [docs/setup-macos-metal.md](docs/setup-macos-metal.md) |
| **faster-whisper-server** | NVIDIA / CUDA alternative | drop-in, same API |

> **Apple Silicon users:** the current alpha is the **mlx-stt sidecar** — a
> multi-engine, multi-accelerator backend. Default is **Cohere Transcribe**
> (2.31% WER, benchmarked best), with **Parakeet** (fastest) and **FluidAudio**
> (runs on the **Neural Engine**, freeing the GPU for a co-resident LLM) one env
> var away. whisper.cpp still works but is no longer the fastest or most accurate.

## Project direction

The repo has a clear arc, visible in the git history, from "make local
transcription work at all" to "run the best-measured model on the right silicon,
alongside an LLM":

1. **Make it work (no patch).** A Bun shim that impersonates Kimaki's OpenAI
   chat-with-audio call and forwards to any local Whisper server.
2. **Make it portable + public.** Multi-backend docs, portable launchers, MIT
   license, a `run-stack.sh` that brings up the whole GPU pipeline as one group,
   and multi-host serving from a single GPU.
3. **Make it good on Apple Silicon.** whisper.cpp with anti-hallucination flags,
   then a Metal **mlx-stt sidecar** running MLX engines natively.
4. **Make it the *best* — provably.** Benchmarked every current open ASR engine
   on an M4 Max (Cohere, Parakeet, Qwen3-ASR, Granite 4.1, FluidAudio, Whisper)
   with real WER on a fixed corpus, and made the winner the default
   (see [benchmarks](docs/benchmarks-apple-silicon.md)).
5. **Make it coexist with a brain.** Wire in **FluidAudio** so transcription runs
   on the **Neural Engine** instead of the GPU — letting a full local assistant
   (LLM brain on the GPU + voice on the ANE) run on **one Mac** with no contention
   (see [full-wendy-one-mac](docs/full-wendy-one-mac.md)).
6. **Make it automatic and correct.** A full re-index measured the live
   brain-plus-ears contention (Cohere −31% brain speed, FluidAudio −14%), so the
   sidecar now **picks the engine per request** (`auto`: ANE while the brain is up,
   Cohere otherwise). It also fixed anti-aliased resampling (WER 2.31% → 1.98% on
   real 48 kHz input), format sniffing for mislabeled uploads, and non-blocking
   inference.

The arc is visible in `git log`; each stage above corresponds to real commits.

**Where it's going:** the shim stays a fixed, hardware-agnostic contract; the
backend keeps tracking the ASR frontier. Model choices are not guesses — they are
re-benchmarked on the target hardware and the default follows the data. Open
pathways (re-measure before adopting):

- **Persistent FluidAudio server** — drop the ~0.15 s CLI spawn + model load per call.
- **TTS on the ANE** — FluidAudio's CoreML Kokoro would remove the ~10–13 s speaches
  cold start after idle and keep the whole voice layer off the GPU.
- **Streaming STT** — Parakeet TDT can transcribe while you speak, for live voice.
- **Kimaki base URL** — Kimaki 1.3.0 hardcodes the OpenAI URL; pin 1.2.x until it is
  configurable again ([details](docs/kimaki-integration.md)).
- **New leaderboard entrants** — benchmark, then adopt only if they win on this workload.

Current defaults, at a glance:

| Layer | Default (Apple Silicon) | Why |
|---|---|---|
| Kimaki | **1.2.x, pinned** | 1.3.0 ignores `OPENAI_BASE_URL` |
| Shim | :7070, `sk-` key | stable protocol bridge |
| STT engine | **`auto`** | FluidAudio (ANE) while the brain is up, Cohere (GPU) while it is down |
| STT accuracy tier | **Cohere Transcribe** (MLX int8) | most accurate (2.31% WER; 1.98% on 48 kHz with soxr) |
| STT fallbacks | Parakeet → Whisper | European langs / 99-language long tail |
| Brain | MTPLX Qwen3.8-27B (Wendy, on demand) | owns the GPU while thinking |
| TTS | Kokoro via speaches (lazy) | on-demand, minimal RAM |

## Quick start (Apple Silicon — recommended)

The current alpha stack: the shim + the **mlx-stt sidecar** (`auto` engine).

```bash
# 1. The shim
git clone <this-repo> kimaki-whisper-shim
cd kimaki-whisper-shim && bun install
cp .env.example .env
#    set WHISPER_BASE_URL=http://localhost:8001/v1  (the mlx-stt sidecar)
#    set WHISPER_MODEL=whisper-1
./scripts/run-shim.sh         # leave running

# 2. The mlx-stt sidecar (owns /v1/audio/transcriptions on :8001)
cd servers/mlx-stt
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python server.py    # auto engine; run under launchd to stay warm

# 3. Wire Kimaki (pinned 1.2.x — 1.3.0 ignores OPENAI_BASE_URL)
export OPENAI_API_KEY=sk-local-shim
export OPENAI_BASE_URL=http://localhost:7070/v1
kimaki                        # not `npx kimaki@latest`
```

Full setup, engine switching (`./engine.sh`), and env
reference: [servers/mlx-stt/README.md](servers/mlx-stt/README.md). Benchmarks that
chose these defaults: [docs/benchmarks-apple-silicon.md](docs/benchmarks-apple-silicon.md).

## Quick start (NVIDIA / speaches)

### 1. Run the shim

```bash
git clone <this-repo> kimaki-whisper-shim
cd kimaki-whisper-shim
cp .env.example .env          # edit WHISPER_BASE_URL if the backend is remote
bun install
./scripts/run-shim.sh         # auto-respawn wrapper; leave running
```

### 2. Run the Whisper backend (speaches, GPU)

```bash
# One-time: clone + install speaches
git clone https://github.com/speaches-ai/speaches.git ~/speaches-server
cd ~/speaches-server && uv venv && uv sync

# Launch with the CUDA/cuDNN lib-path fix + model preload
SPEACHES_DIR=~/speaches-server /path/to/kimaki-whisper-shim/scripts/run-speaches.sh
```

`scripts/run-speaches.sh` handles the WSL2 gotcha where only the base CUDA driver
is injected but cuDNN is not — it adds the venv's bundled `nvidia/*/lib` dirs to
`LD_LIBRARY_PATH` so faster-whisper (CTranslate2) can load `libcudnn_cnn.so.9`.
It also preloads the model and keeps it resident (`STT_MODEL_TTL=-1`) so there's
no cold-load penalty per voice note. All knobs are env vars — see the top of the
script.

### 3. Wire Kimaki (no patch)

```bash
export OPENAI_API_KEY=sk-local-shim               # use an "sk-" value
export OPENAI_BASE_URL=http://localhost:7070/v1   # routes to the shim
kimaki                                            # pinned 1.2.x
```

> **Pin Kimaki 1.2.x and use an `sk-` key.** Kimaki 1.3.0 hardcodes
> `https://api.openai.com/v1` and ignores `OPENAI_BASE_URL`. Older Kimaki picked
> OpenAI vs Gemini by `apiKey.startsWith('sk-')`; 1.2.x no longer needs the prefix
> for STT but still uses it for TTS. `sk-local-shim` is safe everywhere. See
> [docs/kimaki-integration.md](docs/kimaki-integration.md).

Full instructions (clearing stored cloud keys, making it durable, troubleshooting)
in **[docs/kimaki-integration.md](docs/kimaki-integration.md)**.

Serving **multiple Kimaki hosts from one GPU** (LAN exposure, auth ordering, remote monitoring): [docs/multi-host.md](docs/multi-host.md).

## One command for the whole GPU stack (`run-stack.sh`)

The shim is a thin proxy — it needs speaches running behind it. Instead of
launching the two services separately, `scripts/run-stack.sh` brings up **both as
one process group**: it starts speaches, waits for it to be healthy, then starts
the shim. On stop, a single group-SIGTERM tears both down and frees the GPU.

```bash
SPEACHES_DIR=~/speaches-server ./scripts/run-stack.sh
```

This is the launcher to point Kimaki's **`/whisper-start`** at, so one command
spins up your entire transcription pipeline and `/whisper-stop` shuts it all down
(freeing VRAM). Configure it in Discord:

```
/whisper-setup  backend: Custom  command: /abs/path/to/kimaki-whisper-shim/scripts/run-stack.sh  health-url: http://localhost:7070/v1
```

or in a terminal:

```bash
kimaki whisper setup \
  --command "$PWD/scripts/run-stack.sh" \
  --health-url http://localhost:7070/health
kimaki whisper start   # brings up speaches + shim; /whisper-stop tears both down
```

Knobs (all env vars): `SPEACHES_DIR`, `SPEACHES_HEALTH`, `SPEACHES_WAIT_SECS`,
`SHIM_LAUNCHER`.

## Configuration (`.env`)

| Var | Default | Notes |
|---|---|---|
| `SHIM_PORT` | `7070` | Port the shim listens on |
| `WHISPER_BASE_URL` | `http://localhost:8000/v1` | Backend URL. Use the host LAN IP if the backend is on another machine (e.g. shim in WSL2, Whisper on Windows GPU) |
| `WHISPER_MODEL` | `Systran/faster-whisper-large-v3` | HF id for speaches; `whisper-1` for whisper.cpp |
| `WHISPER_API_KEY` | `none` | Most local backends need no key |
| `WHISPER_LANGUAGE` | `` | `""` = autodetect |
| `SHIM_API_KEY` | `` | If set, requires Kimaki's `OPENAI_API_KEY` to match |
| `SHIM_LOG_LEVEL` | `info` | `debug` \| `info` \| `error` |

## Smart features (rule-based, no second LLM)

The shim reproduces the behaviour Kimaki asks its transcription model to perform,
deterministically — no extra model call:

- **Queue detection** — "queue this message …" → sets `queueMessage: true` and
  strips the phrase from the transcript.
- **Agent selection** — "use the X agent" / "switch to X agent" → sets `agent`
  (only against the agent enum Kimaki provided). Plain speech like "plan the
  refactor" does **not** trigger it.

## Health & smoke test

```bash
curl http://localhost:7070/health      # {"ok":true,...}   (shim)
curl http://localhost:8000/health      # {"message":"OK"}  (speaches backend)

# Full end-to-end (downloads a JFK sample, transcribes, checks tool call):
./scripts/smoke-test.sh
```

## Split-machine setups (WSL2 + Windows GPU, etc.)

If the shim and the Whisper backend run on **different machines** (common: shim
in WSL2, speaches on the Windows GPU host), set `WHISPER_BASE_URL` to the
backend's **LAN IP**, not `localhost` — WSL2's `localhost` is not the Windows
host. Start the backend with `--host 0.0.0.0` so it's reachable.

## Repository layout

```
kimaki-whisper-shim/
├── src/
│   ├── index.ts        Bun HTTP server: OpenAI chat-completions -> Whisper
│   ├── whisper.ts      OpenAI-compatible /v1/audio/transcriptions client
│   ├── postprocess.ts  Rule-based queue + agent detection
│   └── config.ts       Env-driven config
├── scripts/
│   ├── run-shim.sh     Shim runner with auto-respawn
│   ├── run-speaches.sh Portable speaches launcher (CUDA/cuDNN fix + preload)
│   ├── run-stack.sh    Full GPU stack (speaches + shim) as one process group
│   └── smoke-test.sh   End-to-end verification
├── docs/
│   ├── kimaki-integration.md      Wiring Kimaki to the shim
│   ├── setup-macos-metal.md       Apple Silicon (whisper.cpp / Metal)
│   ├── benchmarks-apple-silicon.md     M4 Max engine benchmarks (Cohere/Parakeet/Qwen/Granite/FluidAudio)
│   ├── benchmarks-fluidaudio-build.md  Building the CoreML/ANE Parakeet CLI (non-obvious fix)
│   ├── full-wendy-one-mac.md      Brain (GPU) + ears (ANE) on one Mac, no contention
│   ├── multi-host.md              Serving several Kimaki hosts from one GPU
│   └── connect-kimaki-to-local-llm.md  Bonus: local LLM as a /model provider
├── servers/
│   └── mlx-stt/                   Metal/ANE STT sidecar (Cohere/Parakeet/FluidAudio/Whisper, multi-tier)
├── .env.example
└── README.md
```

## Companion: run a local LLM in Kimaki too

Not required for transcription, but if you also want to serve a **local LLM**
(llama.cpp) as a selectable Kimaki `/model`, see
[docs/connect-kimaki-to-local-llm.md](docs/connect-kimaki-to-local-llm.md).

## License

MIT — see [LICENSE](LICENSE).
