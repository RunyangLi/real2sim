#!/usr/bin/env bash
# 在云电脑上把代码、结果、原始数据集打成一个包：real2sim_ffd0_package.zip（约 4 GB）。
# 包里的大文件本来就是压缩过的，所以只打包、不再压缩。用硬链接组目录，不额外占盘。
# 包的内容说明见 ffd0/LOCAL_PACKAGE.md。
set -euo pipefail
VX=${VX:-$HOME/vx}
REPO=${REPO:-$VX/real2sim_ffd0}
DL=${DL:-$HOME/Downloads}
OUT=${OUT:-$VX/pkg}
P="$OUT/real2sim_ffd0_package"
Z="$OUT/real2sim_ffd0_package.zip"
if [ -e "$P" ] || [ -e "$Z" ]; then echo "已存在 $P 或 $Z，先手动挪开"; exit 1; fi

link_or_copy() { ln "$1" "$2" 2>/dev/null || cp "$1" "$2"; }

mkdir -p "$P/results_full/logs" "$P/datasets"
cp -r "$REPO/ffd0" "$P/ffd0"
find "$P/ffd0" -name __pycache__ -type d -prune -exec rm -r {} +
cp "$REPO/ffd0/LOCAL_PACKAGE.md" "$P/README_package.md"
cp -rl "$VX/out/ffd_sam3d" "$P/results_full/ffd_sam3d" 2>/dev/null || cp -r "$VX/out/ffd_sam3d" "$P/results_full/ffd_sam3d"
cp -rl "$VX/out/sam3d_init" "$P/results_full/sam3d_init" 2>/dev/null || cp -r "$VX/out/sam3d_init" "$P/results_full/sam3d_init"
cp "$VX"/*.log "$P/results_full/logs/" 2>/dev/null || true
link_or_copy "$DL/GSO.zip" "$P/datasets/GSO.zip"
link_or_copy "$DL/MonoPhysics Dataset-20261218T121841Z-1-001.zip" "$P/datasets/MonoPhysics_Dataset_part1.zip"
link_or_copy "$DL/MonoPhysics Dataset-20261218T121841Z-1-002.zip" "$P/datasets/MonoPhysics_Dataset_part2.zip"

if command -v zip >/dev/null 2>&1; then
  ( cd "$OUT" && zip -0 -q -r real2sim_ffd0_package.zip real2sim_ffd0_package )
else
  ( cd "$OUT" && python3 - <<'PY'
import os, zipfile
with zipfile.ZipFile("real2sim_ffd0_package.zip", "w", zipfile.ZIP_STORED, allowZip64=True) as z:
    for dp, dn, fn in os.walk("real2sim_ffd0_package"):
        for f in sorted(fn):
            z.write(os.path.join(dp, f))
PY
  )
fi
echo "files in package: $(find "$P" -type f | wc -l)"
du -sh "$P" | cut -f1
ls -l "$Z"
sha256sum "$Z"
echo PACKAGE_DONE
