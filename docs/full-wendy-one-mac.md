# Running a full local Wendy on one Mac (brain + ears, no GPU contention)

An M-series Mac has **two independent ML accelerators**: the **Metal GPU** and
the **Apple Neural Engine (ANE)**. This lets a single Mac run both the **LLM brain**
and the **voice transcription layer** at the same time — *if* you keep them on
different accelerators.

```
                    WENDY on ONE M4 Max (36 GB)
   ┌──────────────────────────────────────────────────────────────┐
   │   BRAIN (MLX LLM)              EARS (STT) + VOICE (TTS)        │
   │   ┌────────────────┐           ┌──────────────────────────┐   │
   │   │  MLX LLM        │           │  FluidAudio Parakeet     │   │
   │   │  on the GPU     │ ─no clash─│  on the NEURAL ENGINE    │   │
   │   │  (Metal)        │           │  (ANE, ~66 MB)           │   │
   │   └────────────────┘           └──────────────────────────┘   │
   │          │                                │                    │
   │     whole GPU + RAM               separate silicon;            │
   │                                   Kokoro TTS lazy on demand    │
   └──────────────────────────────────────────────────────────────┘
```

## Why this works

The default STT engines (Cohere, Parakeet-MLX) run on the **Metal GPU** — the same
silicon an MLX LLM needs. Running both there means they contend for GPU time and
memory bandwidth.

**FluidAudio runs Parakeet on the ANE via CoreML** instead. The ANE is a separate
accelerator the LLM does not touch, so transcription and the brain run in
parallel with no GPU contention. See
[benchmarks-fluidaudio-build.md](./benchmarks-fluidaudio-build.md) to build it and
[benchmarks-apple-silicon.md](./benchmarks-apple-silicon.md) for the numbers.

## The mlx-stt server supports it natively

The `mlx-stt` server (the Metal STT sidecar that owns `/v1/audio/transcriptions`)
has a `fluidaudio` engine tier. Select it by env var and it routes transcription
to the ANE, keeping Cohere/Parakeet/Whisper as automatic fallbacks:

```bash
MLX_STT_ENGINE=fluidaudio     # ANE primary (frees the GPU for the LLM)
MLX_STT_ENGINE=cohere         # GPU, most accurate (default when no LLM is resident)
MLX_STT_ENGINE=parakeet       # GPU, fastest MLX transducer
MLX_STT_ENGINE=whisper        # GPU, widest languages

MLX_STT_FLUIDAUDIO_CLI=~/fluidaudio/FluidAudio/.build/out/Products/Release/fluidaudiocli
MLX_STT_FLUIDAUDIO_MODEL=v3   # v2|v3|phonon2|unified|...
MLX_STT_FLUIDAUDIO_UNITS=ane  # ane|gpu|cpu|all
```

`/health` reports `"device": "ane"` when the ANE primary is active, and
`"fluidaudio_available": true/false` so you can confirm the CLI was found.

## Switching modes

A one-command toggle reloads the launchd service with the chosen engine:

```bash
~/mlx-stt/engine.sh              # show current engine + live device
~/mlx-stt/engine.sh fluidaudio   # full-Wendy mode: STT on ANE, GPU free for the LLM
~/mlx-stt/engine.sh cohere       # STT-only machine: most accurate, STT on GPU
```

## When to use which

| Situation | Engine | Why |
|---|---|---|
| **LLM brain resident on this Mac** | `fluidaudio` | STT on the ANE leaves the whole GPU for the LLM |
| STT-only machine (no local LLM) | `cohere` | Most accurate (2.31% WER); the GPU is free anyway |
| Need max STT throughput, no LLM | `parakeet` | Fastest MLX transducer (95× RT) |

## Tradeoff

FluidAudio (ANE) measured **3.30% clean WER** vs Cohere's **2.31%** — slightly
less accurate. On short clean voice notes that is roughly one word in a hundred,
usually zero actual difference. The payoff is a **free GPU** for the brain. If
accuracy is paramount and no LLM is resident, stay on `cohere`.
</content>
