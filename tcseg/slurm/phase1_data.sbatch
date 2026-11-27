#!/bin/bash
#SBATCH --job-name=tcseg-phase1
#SBATCH --account=eecs542f26s001_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=04:00:00
#SBATCH --output=/home/amrithap/eecs542/logs/%x-%j.out

# Phase 1: extract zips (top level only) -> registry -> ring traces -> per-core label cache.
# File budget on class scratch: ~360 extracted files + ~9 per used core.
set -euo pipefail
DATA=/scratch/eecs542f26s001_class_root/eecs542f26s001_class/amrithap/data
PY=~/miniforge3/envs/tcseg/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd ~/eecs542/tcseg

# 1. extract once, flattened; the RoiSet zips inside stay zipped.
#    Python zipfile, not unzip: UnZip 6.00 on the cluster misflags >4 GB zip64 archives as zip bombs.
for kind in tif:all-tif-files csv:all-csv-files pos:all-pos-files roizip:all-zip-files; do
  d=$DATA/raw/${kind%%:*}; z=$DATA/${kind#*:}-nov16.zip
  if [ ! -f "$d/.done" ]; then
    mkdir -p "$d"
    $PY - "$z" "$d" <<'EOF'
import sys, zipfile, os
z, d = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(z) as zf:
    for i in zf.infolist():
        name = os.path.basename(i.filename)            # flatten, like unzip -j
        if i.is_dir() or not name or "__MACOSX" in i.filename or name.startswith("."):
            continue
        out = os.path.join(d, name)
        if os.path.exists(out) and os.path.getsize(out) == i.file_size:
            continue                                   # already complete
        with zf.open(i) as src, open(out + ".part", "wb") as dst:   # CRC checked on read
            while chunk := src.read(1 << 24):
                dst.write(chunk)
        os.replace(out + ".part", out)                 # no half-written files left behind
EOF
    touch "$d/.done"
  fi
  echo "$d: $(ls "$d" | wc -l) files"
done

# 2. registry: manifest.csv, EXCLUDED.md, registry.json
$PY -m tcseg.registry --raw $DATA/raw --out $DATA/processed

# 3. ring traces for used cores (intermediates deleted per core)
$PY -m tcseg.run_ring_tracer --registry $DATA/processed/registry.json \
    --out $DATA/processed/rings --workers 8 ${TRACER_FORCE:+--force}

# 4. per-core arrays + qa.png
$PY -m tcseg.labels --registry $DATA/processed/registry.json \
    --rings $DATA/processed/rings --out $DATA/processed/cores

echo "files under processed: $(find $DATA/processed -type f | wc -l)"
du -sh $DATA/raw $DATA/processed
