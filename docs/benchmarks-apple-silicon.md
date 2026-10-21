# ASR engine benchmarks — Apple Silicon (M4 Max)

A provable, reproducible comparison of local speech-to-text engines for the
Kimaki voice-note workload, run on an **Apple M4 Max (14 cores, 36 GB, macOS
26.6.2)** on **21 Oct 2026**. Every number here was measured on that machine, not
copied from a leaderboard — leaderboard WER is on hard datasets and does not
predict performance on short, clean voice notes.

## TL;DR

For English/European Discord voice notes on Apple Silicon, ranked for this
workload:

| Rank | Engine | Why |
|---|---|---|
| 🥇 | **Cohere Transcribe** (MLX int8) | Most accurate (2.31% clean WER), still ~60× real time |
| 🥈 | **Parakeet TDT 0.6b-v3** (MLX bf16) | Fastest (95× RT), accuracy within 0.7 WER |
| 🥉 | **FluidAudio v3** (CoreML/ANE) | ~0.19 s/call on the Neural Engine, frees the GPU |

The production stack uses **Cohere primary → Parakeet fallback → Whisper
fallback** (see [setup-macos-metal.md](./setup-macos-metal.md)).

## Results

Corpus: 12 clean LibriSpeech `test-clean`-style clips (130 s total) + the same 12
with pink noise at ~15 dB SNR and a 3 s low-noise tail (simulating real
voice-note conditions). WER is computed against ground-truth transcripts after
lowercasing, punctuation removal, and whitespace normalisation (`jiwer`).

| Engine | Params | Clean WER | Noisy WER | Speed | Languages | License |
|---|---|---|---|---|---|---|
| **Cohere Transcribe** (int8) | 2B | **2.31%** 🥇 | **4.95%** 🥇 | 60× RT | 14 | Apache-2.0 |
| **Parakeet TDT 0.6b-v3** (bf16) | 0.6B | 2.97% | 5.28% | **95× RT** 🥇 | 25 | CC-BY-4.0 |
| Qwen3-ASR 1.7B | 1.7B | 2.97% | **4.95%** 🥇 | 24× RT | 52 | Apache-2.0 |
| Granite Speech 4.1 NAR | 2B | 2.97% | 6.27% | 80× RT | 6 | Apache-2.0 |
| **FluidAudio v3** (CoreML/ANE) | 0.6B | 3.30% | 5.28% | 0.19 s/call¹ | 25 | — |
| Qwen3-ASR 0.6B | 0.6B | 4.29% | 7.92% | 50× RT | 52 | Apache-2.0 |

¹ FluidAudio was benchmarked through its CLI, which spawns a process **per file**;
that overhead caps the batch RTFx at ~58–72×. The true per-invocation
wall-clock — including process spawn **and** model load from warm cache — is
**0.19 s for a 2.8 s clip**, matching the published ANE numbers. In a persistent
server it would be far faster; the CLI measurement understates the engine.

### Reading the table

- **Accuracy clusters tightly.** On clean audio, four engines land within ~1 WER
  point. On a short clean voice note that is often **zero actual word
  difference** — so for this workload, speed and hallucination behaviour matter
  more than the WER ranking.
- **Leaderboard ≠ your workload.** Granite 4.1 tops the public Open ASR
  Leaderboard (5.33% average) but was the **worst on our noisy set** (6.27%).
  Its edge shows on hard benchmark audio, not clean voice notes.
- **Cohere is the accuracy pick**; **Parakeet is the speed pick**; both
  transcribe a 1-minute note in ~1 s, so the speed gap is imperceptible.
- **FluidAudio (ANE)** is the only engine that runs on the **Neural Engine**
  instead of the GPU, leaving the GPU free for a co-resident LLM. Its accuracy is
  marginally lower, but the GPU-headroom benefit is real on a shared machine.

## Why not Whisper as primary?

For reference, the Whisper family on the same leaderboard: `large-v3` 7.44% WER,
`large-v3-turbo` 7.83%. Every model above beats it on accuracy. Whisper's moat is
**language coverage (99 languages)**, which is why it stays as the final fallback
tier for the long tail (Thai, Hindi, etc.).

## Low-level optimisations tested

| Optimisation | Result |
|---|---|
| Parakeet chunk size (120/15 vs 60/10 vs 30/5) | **120/15 is optimal**; smaller chunks are *slower* (overlap overhead), not faster |
| bf16 vs fp16 (Parakeet) | **bf16 correct** on M4 (native bf16); fp16 showed no gain |
| Encoder on ANE vs GPU (FluidAudio) | ANE path works (`--encoder-compute-units ane`), ~0.19 s/call, frees the GPU |
| Whisper fallback quantisation | Must use `whisper-large-v3-turbo-q4` (ships `weights.npz`); the `-8bit` MLX repo ships `safetensors`, which `mlx-whisper` **cannot load** (`[load_npz]` error) |

## Reproducing

All engines were driven through a small `jiwer`-based harness on the corpus
above. Install the runtimes into a Python 3.13 venv:

```bash
# Parakeet + Whisper
pip install -U parakeet-mlx mlx-whisper mlx
# Qwen3-ASR
pip install -U mlx-qwen3-asr
# Granite 4.1 (via mlx-audio)
pip install -U mlx-audio        # model: mlx-community/granite-speech-4.1-2b-nar-mlx
# Cohere Transcribe (needs Python 3.13)
pip install "mlx-speech @ git+https://github.com/appautomaton/mlx-speech"
#   model: appautomaton/cohere-asr-mlx  (mlx-int8/)
```

FluidAudio (CoreML/ANE) is a Swift package — see
[benchmarks-fluidaudio-build.md](./benchmarks-fluidaudio-build.md) for the build,
which has a non-obvious failure mode.

## Model identifiers

| Engine | Hugging Face repo |
|---|---|
| Cohere Transcribe | `appautomaton/cohere-asr-mlx` (`mlx-int8/`) |
| Parakeet v3 | `mlx-community/parakeet-tdt-0.6b-v3` |
| Qwen3-ASR | `Qwen/Qwen3-ASR-0.6B`, `Qwen/Qwen3-ASR-1.7B` |
| Granite 4.1 NAR | `mlx-community/granite-speech-4.1-2b-nar-mlx` |
| FluidAudio v3 | `FluidInference/parakeet-tdt-0.6b-v3-coreml` (via CLI) |
| Whisper fallback | `mlx-community/whisper-large-v3-turbo-q4` |
</content>
