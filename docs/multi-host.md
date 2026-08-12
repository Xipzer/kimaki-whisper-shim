# Serving multiple Kimaki hosts from one GPU

One box runs the Whisper stack (shim + backend + GPU); other machines on the LAN
send their Kimaki voice notes to it. The shim is **stateless protocol
translation** — no sessions, no per-host state — so any number of Kimaki hosts
can share one instance. Concurrent requests serialize onto the single resident
model; for human voice-note traffic the worst case is a few seconds of queueing,
with no extra VRAM per client.

```
GPU box (e.g. 192.0.2.10)                 Remote Kimaki host(s)
┌──────────────────────────────┐
│ speaches :8000  (localhost   │
│    only — never exposed)     │
│        ▲                     │
│ shim  :7070  0.0.0.0 ────────┼───LAN───►  voice notes from any
│   SHIM_API_KEY required      │            Kimaki on the subnet
└──────────────────────────────┘
```

Only **:7070** is ever exposed. The backend (:8000) stays internal — the shim
reaches it over localhost.

## Ordering matters: set the key BEFORE opening the port

Do these strictly in this order. The natural reading — "expose the port, then
configure auth" — leaves a window where an **unauthenticated GPU job queue is
sitting on your LAN**.

1. **Set the key** in the shim's `.env`:

   ```bash
   echo "SHIM_API_KEY=$(openssl rand -hex 24)" >> .env
   ```

2. **Restart the shim** and verify auth is actually enforced *from the shim box*:

   ```bash
   curl -s -o /dev/null -w '%{http_code}\n' -X POST \
     http://localhost:7070/v1/chat/completions \
     -H 'content-type: application/json' -d '{"messages":[]}'
   # MUST print 401. If it prints 400, the key is not loaded — stop here.
   ```

   (401 = auth rejected the request; 400 = auth passed and the payload was
   parsed — i.e. **no auth**.)

3. **Only now** open the port (firewall rule / portproxy — see below).

4. **Verify from the remote host** that no-key → 401 and correct-key → a
   `transcriptionResult` tool call, before pointing any Kimaki at it.

## Wiring the remote Kimaki — the env var is a trap

`OPENAI_BASE_URL` is **process-global and inherited by the OpenCode child
process**. The AI SDK applies it to *any* OpenAI client without an explicit
`baseURL` — that's exactly how the localhost wiring works, and exactly why it's
dangerous on a machine whose OpenCode has a **real `openai` provider**: genuine
model calls would be routed into the Whisper bridge and fail.

In order of preference:

1. **Transcription-scoped config (fork / PR #158 line):** store the URL in the
   DB via `/whisper-setup transcription-url: http://<gpu-box>:7070/v1` (and set
   the transcription key to the shim secret via `/transcription-key`). Consumed
   only by the voice path; env stays untouched; nothing leaks.

2. **Published Kimaki (no scoped seam exists):** set
   `OPENAI_API_KEY=<shim secret>` + `OPENAI_BASE_URL=http://<gpu-box>:7070/v1`
   in Kimaki's environment **and pin an explicit
   `baseURL: "https://api.openai.com/v1"`** inside the OpenCode `openai`
   provider config. The explicit option beats the env fallback, which contains
   the blast radius. This is a mitigation, not a design.

The remote Kimaki presents the shim secret as its OpenAI key — the SDK sends it
as the bearer token automatically. The check is a plain shared-secret
comparison; there is no host binding.

## Windows/WSL2 port plumbing

If the shim runs inside WSL2, the Windows host needs a `netsh portproxy` entry
for :7070 plus a firewall rule (elevated). Two gotchas:

- **The WSL2 VM's IP rotates across reboots.** A portproxy pointing at a stale
  IP fails silently. Re-point the proxy at the current WSL IP on every boot
  (startup script / scheduled task) — and audit any *existing* rules (:22 etc.):
  if nothing re-points them, they've survived on luck, not design.
- Bind checks: the shim already listens on `0.0.0.0:7070`; the backend must NOT
  be exposed — no portproxy for :8000.

## Monitoring — remote hosts cannot see the real failure mode

The shim's `/health` only proves **the shim process** is up. Its backend
(speaches) can be dead behind it, in which case every transcription returns
`[inaudible audio]` while health stays green. A local operator eventually
notices; **a remote host has no way to** — so in the multi-host setup, monitor
with a real transcription probe, not the health endpoint:

```bash
# real probe: send a short known clip with the key, expect a real transcript
curl -s -m60 http://<gpu-box>:7070/v1/chat/completions \
  -H "authorization: Bearer $SHIM_API_KEY" -H 'content-type: application/json' \
  --data-binary @kimaki-shaped-request.json | grep -q transcriptionResult
```

A green `/health` plus a failing probe means: shim up, backend down — restart
the stack on the GPU box (`run-stack.sh` / `/whisper-start`).
