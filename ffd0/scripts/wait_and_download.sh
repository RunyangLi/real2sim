#!/usr/bin/env bash
# Wait until Hugging Face grants access to facebook/sam-3d-objects, then download the checkpoints.
export HTTPS_PROXY=http://127.0.0.1:7890 HTTP_PROXY=http://127.0.0.1:7890
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sam3
cd ~/vx/sam-3d-objects || exit 1
until python -c "from huggingface_hub import auth_check; auth_check('facebook/sam-3d-objects')" 2>/dev/null; do echo "$(date '+%F %T') ACCESS_PENDING"; sleep 180; done
echo "$(date '+%F %T') ACCESS_GRANTED"
ok=0
for try in 1 2 3 4 5; do
  hf download --repo-type model --local-dir checkpoints/hf-download --max-workers 2 facebook/sam-3d-objects && { ok=1; break; }
  echo "$(date '+%F %T') download attempt $try failed, retrying"; sleep 30
done
if [ $ok = 1 ] && [ -d checkpoints/hf-download/checkpoints ]; then mv checkpoints/hf-download/checkpoints checkpoints/hf && echo "$(date '+%F %T') WEIGHTS_DONE"; else echo "$(date '+%F %T') WEIGHTS_INCOMPLETE"; fi
