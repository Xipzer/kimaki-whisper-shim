#!/bin/bash
# Switch the mlx-stt primary engine and reload the launchd service.
#
#   ./engine.sh auto        # default: FluidAudio (ANE) while the brain is up, Cohere otherwise
#   ./engine.sh cohere      # most accurate (GPU), always
#   ./engine.sh fluidaudio  # ANE path (frees GPU) — full local Wendy (LLM + STT)
#   ./engine.sh parakeet    # fast MLX transducer (GPU)
#   ./engine.sh whisper     # widest languages (GPU)
#   ./engine.sh             # show current engine
#
# "fluidaudio" runs Parakeet on the Apple Neural Engine instead of the Metal GPU,
# leaving the whole GPU free for a co-resident MLX LLM brain — so brain + ears
# run on one Mac without contention. Falls back to Cohere/Parakeet/Whisper.
set -euo pipefail

PLIST="$HOME/Library/LaunchAgents/wendy.mlxstt.plist"
UID_NUM="$(id -u)"

if [ $# -eq 0 ]; then
  cur=$(/usr/libexec/PlistBuddy -c "Print :EnvironmentVariables:MLX_STT_ENGINE" "$PLIST" 2>/dev/null || echo "cohere (default)")
  echo "configured engine: $cur"
  curl -s -m3 http://localhost:8001/health 2>/dev/null | python3 -c "import sys,json;d=json.load(sys.stdin);print(f\"live: {d['engine']} -> active {d['active']} on {d['device']} (brain_up={d['brain_up']}, fluidaudio_available={d['fluidaudio_available']})\")" 2>/dev/null || true
  exit 0
fi

engine="$1"
case "$engine" in auto|cohere|fluidaudio|parakeet|whisper) ;; *) echo "unknown engine: $engine"; exit 1;; esac

/usr/libexec/PlistBuddy -c "Set :EnvironmentVariables:MLX_STT_ENGINE $engine" "$PLIST" 2>/dev/null \
  || /usr/libexec/PlistBuddy -c "Add :EnvironmentVariables:MLX_STT_ENGINE string $engine" "$PLIST"

echo "set engine -> $engine; reloading service..."
launchctl bootout "gui/$UID_NUM/wendy.mlxstt" 2>/dev/null || true
sleep 1
launchctl bootstrap "gui/$UID_NUM" "$PLIST"

for i in $(seq 1 60); do
  if curl -s -m3 http://localhost:8001/health 2>/dev/null | grep -q '"ok":true'; then
    curl -s http://localhost:8001/health | python3 -c "import sys,json;d=json.load(sys.stdin);print(f\"ready: {d['engine']} -> active {d['active']} on {d['device']}\")"
    exit 0
  fi
  sleep 2
done
echo "warning: service did not report healthy within 120s — check ~/.kimaki-whisper/mlxstt.log"
exit 1
