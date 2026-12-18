#!/usr/bin/env bash
# Preflight for running real2sim's managed session (real2sim-harness generate --auth api-key)
# on the cloud machine. Changes nothing; prints what is ready and what is missing.
#
# Before running, in the SAME terminal (the key is read from the environment, never written to a file):
#   export OPENAI_BASE_URL=https://api.aicooklab.site/v1
#   read -rs OPENAI_API_KEY && export OPENAI_API_KEY      # paste the key, press Enter
#   bash r2s_preflight.sh 2>&1 | tee r2s_preflight.log
set -u
REPO="${REPO:-$HOME/real2worlds2real}"
MODEL="${MODEL:-gpt-6-astra}"
say() { printf '\n== %s\n' "$*"; }

say "repo";          ls -d "$REPO/real2sim" && git -C "$REPO" log -1 --format='%h %cd' --date=short
say "gpu";           nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader 2>&1 | head -4
say "blender";       (command -v blender && blender --version | head -1) || ls -d "$HOME"/blender* /opt/blender* 2>/dev/null || echo "MISSING: Blender 4.5 LTS"
say "bubblewrap";    (command -v bwrap && bwrap --ro-bind / / true && echo "bwrap user namespaces OK") || echo "MISSING or blocked: bwrap (sudo apt install bubblewrap)"
say "codex cli";     (command -v codex && codex --version) || echo "MISSING: codex CLI (needed by the managed session)"
say "isaac";         echo "REAL2SIM_SIM_RUNTIME=${REAL2SIM_SIM_RUNTIME:-unset} REAL2SIM_ISAACLAB_ROOT=${REAL2SIM_ISAACLAB_ROOT:-unset}"; ls -d "$HOME"/IsaacLab* "$HOME"/isaac* 2>/dev/null
say "python envs";   ls "$HOME/miniforge3/envs" 2>/dev/null; ls -d "$REPO/real2sim/.venv" "$REPO/real2sim/envs"/* 2>/dev/null

say "harness doctor"
( cd "$REPO" && source env.sh && cd real2sim && for py in "$REPO/real2sim/.venv/bin/python" "$HOME/miniforge3/envs/newton/bin/python" python3; do
    [ -x "$(command -v "$py")" ] && { echo "using $py"; "$py" -m real2sim_harness doctor; break; }; done )

say "endpoint"
if [ -z "${OPENAI_API_KEY:-}" ] || [ -z "${OPENAI_BASE_URL:-}" ]; then
  echo "OPENAI_API_KEY / OPENAI_BASE_URL not set in this terminal - skipped"
else
  H=(-H "Authorization: Bearer $OPENAI_API_KEY" -H "Content-Type: application/json")
  echo -n "GET /models: ";      curl -sS -m 30 "${H[@]}" "$OPENAI_BASE_URL/models" | tr ',' '\n' | grep -o '"id": *"[^"]*"' | tr '\n' ' '; echo
  # The managed session speaks the Responses API (wire_api=responses). A provider with only
  # /chat/completions cannot drive it.
  echo -n "POST /responses ($MODEL): "
  curl -sS -m 60 -o /tmp/r2s_resp.json -w '%{http_code}\n' "${H[@]}" "$OPENAI_BASE_URL/responses" \
       -d "{\"model\":\"$MODEL\",\"input\":\"Reply with the single word: ok\",\"max_output_tokens\":16}"
  head -c 400 /tmp/r2s_resp.json; echo
  echo -n "POST /chat/completions ($MODEL): "
  curl -sS -m 60 -o /tmp/r2s_chat.json -w '%{http_code}\n' "${H[@]}" "$OPENAI_BASE_URL/chat/completions" \
       -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with the single word: ok\"}],\"max_tokens\":16}"
  head -c 300 /tmp/r2s_chat.json; echo
fi

say "pokeflex takes"
for o in FoamDice PlushDice PlushTurtle 3dPrintedBunny; do d="$HOME/pokeflex_work/data/${o}_T1"; [ -d "$d" ] && { echo "$o: $(ls "$d" | tr '\n' ' ')"; find "$d" -maxdepth 3 \( -name '*.mp4' -o -name '*.avi' \) | head -3; }; done
