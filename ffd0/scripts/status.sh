#!/usr/bin/env bash
echo "=== $(date '+%F %T') ==="
echo "[env build] $(grep -c . ~/vx/build_sam3d_env.log) lines; $(grep -E '^BUILD_DONE|^ENV_OK' ~/vx/build_sam3d_env.log | tr '\n' ' ') $(pgrep -f build_sam3d_env.sh >/dev/null && echo RUNNING || echo STOPPED)"
tail -n 4 ~/vx/build_sam3d_env.log | cut -c1-160
echo "[weights] $(tail -n 2 ~/vx/wait_and_download.log | cut -c1-160 | tr '\n' ' ')  size: $(du -sh ~/vx/sam-3d-objects/checkpoints 2>/dev/null | cut -f1)"
echo "[downloads] $(ls -la ~/Downloads 2>/dev/null | grep -i -E 'GSO|Mono|crdownload' | awk '{print $5, $9, $10, $11}' | tr '\n' ';' | cut -c1-300)"
echo "[disk] $(df -h /home | tail -1 | awk '{print $4}') free"
