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

## Measured contention (M4 Max, Qwen3.8-27B via MTPLX)

STT transcribing 30 s notes in a loop while the brain decodes a 400-token reply:

| STT engine | Brain speed | STT latency (30 s note) |
|---|---|---|
| none (brain alone) | 25.1 tok/s | — |
| Cohere (GPU) | 17.3 tok/s (**−31%**) | 0.46 → 0.93 s (**2× slower**) |
| FluidAudio (ANE) | 21.7 tok/s (**−14%**) | 0.45 s (**unchanged**) |

This is a worst case (continuous STT). FluidAudio still costs some brain speed
because the ANE shares unified-memory bandwidth, but far less than a GPU engine.

## Automatic: `MLX_STT_ENGINE=auto` (default)

The `mlx-stt` sidecar picks the engine **per request**. A bare TCP connect to the
brain (`127.0.0.1:8080`, ~0.08 ms, cached 2 s) decides:

- **brain listening** → FluidAudio on the ANE (GPU stays with the brain)
- **brain down** → Cohere on the GPU (best accuracy, GPU is idle anyway)

Both primaries are warmed at boot, so a brain coming up never meets a cold ear.
`/health` shows the live decision:

```json
{"engine": "auto", "active": "fluidaudio", "device": "ane", "brain_up": true, ...}
```

Verified live through the real Kimaki → Wendy → mlx-stt path: brain off →
`stt [cohere]` 0.44 s; brain on → `stt [fluidaudio]` 0.41 s; brain off again →
`stt [cohere]`.

## Pinning an engine

```bash
~/mlx-stt/engine.sh              # configured engine, active engine, brain state
~/mlx-stt/engine.sh auto         # default
~/mlx-stt/engine.sh cohere       # always Cohere (cohere|fluidaudio|parakeet|whisper)
```

## Tradeoff

FluidAudio (ANE) measured **3.30% clean WER** vs Cohere's **2.31%**: slightly
less accurate, roughly one word in a hundred on clean notes. `auto` only pays that
cost while the brain is up, which is exactly when the GPU matters.

## Known limits / next steps

- FluidAudio is driven as a one-shot CLI (~0.15 s spawn + model load per call). A
  persistent Swift server would remove that and make short notes near-instant.
- TTS (Kokoro via speaches) is reaped after 10 min idle; the first sentence after
  that waits for a ~10–13 s cold start. FluidAudio also ships Kokoro on CoreML,
  which would move the mouth onto the ANE too and remove the cold start.
</content>
