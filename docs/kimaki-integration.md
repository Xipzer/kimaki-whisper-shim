# Wiring Kimaki to the shim

Kimaki picks its transcription provider from environment variables. Setting the
two vars below makes Kimaki route Discord voice notes through **this shim**
instead of the paid Gemini/OpenAI cloud transcription.

## The two env vars

```bash
export OPENAI_API_KEY=sk-local-shim               # use an "sk-" value (see note)
export OPENAI_BASE_URL=http://localhost:7070/v1   # routes chat-completions to the shim
```

> **Kimaki version matters — pin 1.2.x.** Kimaki **1.3.0** hardcodes
> `OPENAI_BASE_URL = 'https://api.openai.com/v1'` and no longer reads the env var;
> the transcription base URL is only settable from Kimaki's test harness. On 1.3.0
> voice notes go to the real OpenAI API and fail. Launch with the pinned global
> `kimaki` (1.2.0), **not** `npx kimaki@latest`. Until Kimaki restores a
> configurable base URL, stay on 1.2.x.

- `OPENAI_API_KEY` — use a value starting with **`sk-`**. How Kimaki uses it
  depends on the version:
  - **Earlier versions (`@ai-sdk`-based `voice.js`):** transcription picked OpenAI vs Gemini with
    `apiKey.startsWith('sk-')`; a plain `local-shim` silently routed to Gemini.
  - **1.2.x:** transcription tries any `OPENAI_API_KEY` before Gemini, so the
    prefix is no longer required for STT, but Kimaki's TTS (`generateSpeech`) and
    its key-entry form still classify keys by `sk-`.

  `sk-local-shim` works on every version. The shim does not validate it unless you
  set `SHIM_API_KEY` in `.env`.
- `OPENAI_BASE_URL` — points Kimaki's OpenAI client at the shim. Must end in
  `/v1`. Read by Kimaki ≤ 1.2.x only (see the pin note above).
- **Audio format:** Kimaki 1.2.x decodes Discord Opus itself and sends **48 kHz
  PCM WAV** (`input_audio.format = "wav"`), not OGG. Backends must not trust the
  filename; the mlx-stt sidecar sniffs magic bytes.

> **How it works:** Kimaki transcribes voice notes by sending an OpenAI
> **chat completion** containing a text prompt + an audio file part, forcing a
> `transcriptionResult` tool call (see Kimaki's `voice.ts`). The shim answers
> that exact request shape, so **no Kimaki patching is required** — just point
> the base URL at the shim.

## Clear any stored cloud key first (important)

If Kimaki has a stored Gemini/OpenAI transcription key in its DB, that key can
**override** the env vars. Clear it once:

```bash
python3 - <<'EOF'
import os, sqlite3
db = sqlite3.connect(os.path.expanduser("~/.kimaki/discord-sessions.db"))
cur = db.cursor()
try:
    cur.execute("UPDATE bot_api_keys SET gemini_api_key=NULL, openai_api_key=NULL")
    db.commit()
    print("cleared stored transcription keys")
except Exception as e:
    print("no bot_api_keys table or already clear:", e)
EOF
```

## Making the env vars stick (optional, durable)

Shell exports are lost when Kimaki starts from a different terminal. Two robust
options:

**A. Add to your shell rc** (covers fresh terminals):

```bash
# ~/.bashrc (Linux/WSL) or ~/.zshrc (macOS)
export OPENAI_API_KEY=sk-local-shim
export OPENAI_BASE_URL=http://localhost:7070/v1
```

**B. Patch Kimaki's entry point** (covers every launch path — most durable).
Find `bin.js` and add two lines before the import:

```bash
ls -la ~/.npm/_npx/*/node_modules/kimaki/bin.js 2>/dev/null \
  || find ~ -path '*kimaki/bin.js' 2>/dev/null | head -1
```

```js
#!/usr/bin/env node
// Kimaki -> local Whisper shim (voice-note transcription)
// The key MUST start with 'sk-' so Kimaki resolves the OpenAI provider path.
process.env.OPENAI_API_KEY = process.env.OPENAI_API_KEY || 'sk-local-shim'
process.env.OPENAI_BASE_URL = process.env.OPENAI_BASE_URL || 'http://localhost:7070/v1'
import './dist/bin.js'
```

> A Kimaki package update can overwrite `bin.js`. If voice transcription breaks
> after upgrading Kimaki, re-apply this 2-line patch. (On a clean install the
> env-var route in section A is enough and survives updates; prefer it.)

## Restart & verify

Stop Kimaki (Ctrl+C), open a fresh terminal so the env applies, and start it
again. Send a Discord voice note; watch the shim log:

```
[info] Transcribed N bytes -> "your actual words..."
```

That line proves the audio routed through your local Whisper GPU, not the cloud.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| voice notes fail with an OpenAI 401 / auth error | Kimaki **1.3.0+** ignores `OPENAI_BASE_URL` and calls api.openai.com | run the pinned `kimaki` 1.2.x, not `npx kimaki@latest` |
| `requires a Gemini key` / routes to Gemini | old Kimaki + `OPENAI_API_KEY` without `sk-` | set `OPENAI_API_KEY=sk-local-shim`, restart Kimaki |
| `requires an API key` in Discord | stored cloud key overrides env | run the DB-clear above, restart Kimaki |
| voice note fails, `ECONNREFUSED 7070` | shim not running | start the shim (`./scripts/run-shim.sh`) |
| `ECONNREFUSED 8000` or backend error | backend not running | start speaches / whisper.cpp / mlx-stt |
| transcription still hits the cloud | env not applied to Kimaki's process | use rc export or the `bin.js` patch, restart |
