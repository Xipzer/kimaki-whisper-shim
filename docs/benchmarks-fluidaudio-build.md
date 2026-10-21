# Building FluidAudio (CoreML/ANE Parakeet) on macOS

FluidAudio runs Parakeet on the **Apple Neural Engine** via CoreML — the only
engine in our [benchmarks](./benchmarks-apple-silicon.md) that keeps the GPU
free. Its Swift build has a **non-obvious failure mode** that made it look like
"the build hangs forever." This documents the diagnosis and the fix.

## Symptoms

- `swift build` appears to hang: `.build` stays near 0 bytes, no `.o` files,
  for 15–20+ minutes.
- The log repeatedly shows `Downloading binary artifact …
  NemoTextProcessing.xcframework.zip`.
- The build never produces a binary.

## Root cause

FluidAudio's `Package.swift` declares a **`.binaryTarget` with a remote URL**:

```swift
.binaryTarget(
    name: "NemoTextProcessing",
    url: "https://github.com/FluidInference/text-processing-rs/releases/download/v0.3.1/NemoTextProcessing.xcframework.zip",
    checksum: "5fa8c10d4ec26c1bb2413125f351a7222a4c68a23b74476680fbada7e26fc6aa"
),
```

The 87 MB artifact is served from the GitHub release-assets CDN, which **throttles
and truncates** the download. SwiftPM fetches a partial file (we saw 71 MB and
47 MB on separate attempts), the **checksum fails**, SwiftPM discards it and
**silently retries** — forever. Hence the "0-byte artifact that never finishes."

A **second, independent bug**: the executable product is named **`fluidaudiocli`**,
not `fluidaudio`. Building `--product fluidaudio` fails to produce the CLI.

## Fix

**1. Download the artifact reliably (with resume) and verify the checksum:**

```bash
URL="https://github.com/FluidInference/text-processing-rs/releases/download/v0.3.1/NemoTextProcessing.xcframework.zip"
curl -L --retry 5 --retry-delay 3 -C - -H "Accept-Encoding: identity" \
  -o /tmp/nemo.zip "$URL"
shasum -a 256 /tmp/nemo.zip
# must equal 5fa8c10d4ec26c1bb2413125f351a7222a4c68a23b74476680fbada7e26fc6aa
```

`-C -` (resume) is the key flag — it completes the file across the CDN's
truncations instead of restarting each time.

**2. Seed SwiftPM's artifact cache** with the verified zip so the build skips the
download. SwiftPM keys the cache by the URL with non-alphanumerics replaced by
underscores:

```bash
ART=~/Library/Caches/org.swift.swiftpm/artifacts
KEY=$(echo "$URL" | sed 's/[^a-zA-Z0-9]/_/g')
cp /tmp/nemo.zip "$ART/$KEY"
```

**3. Build the correct product:**

```bash
cd FluidAudio
swift build -c release --product fluidaudiocli
# Build complete! (~93 s once the artifact is cached)
```

The binary lands at:

```
.build/out/Products/Release/fluidaudiocli
```

## Usage

```bash
FA=.build/out/Products/Release/fluidaudiocli

# Transcribe on the Neural Engine (default encoder placement is `ane`)
"$FA" transcribe audio.wav --model-version v3 --encoder-compute-units ane --language en

# Encoder placement options: ane (default), gpu, cpu, all
# Model versions: v2, v3, redux, ultra, phonon2, tdt-ctc-110m, tdt-ja, unified
```

First run downloads the CoreML model (`FluidInference/parakeet-tdt-0.6b-v3-coreml`)
and compiles it for the ANE; subsequent runs are warm.

## Measured performance (M4 Max)

- **0.19 s wall-clock per invocation** for a 2.8 s clip — including process spawn
  **and** model load from warm cache. This matches FluidAudio's published ANE
  numbers and is the fastest short-clip latency of any engine tested.
- Accuracy: 3.30% clean / 5.28% noisy WER (slightly below Cohere's 2.31% and
  Parakeet-MLX's 2.97%).

## When to use it

FluidAudio is worth wiring in when you run a **co-resident LLM on the same Mac**:
it keeps Parakeet on the Neural Engine and leaves the entire GPU for the LLM. For
a dedicated STT box, the MLX engines (Cohere/Parakeet) are simpler and at least as
accurate. There is **no prebuilt CLI binary** release, so the Swift build above is
the only route.
</content>
