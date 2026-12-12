#!/bin/bash
#SBATCH --partition=amperenodes
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --job-name=skillmoe-recruited-smoke
set -euo pipefail
ROOT="${SKILL_MOE_ROOT:-$HOME/skillmoe-routed-v1}"
RUN="$ROOT/experiments/runs/routed-primary"
export SKILL_MOE_ROOT="$ROOT" SKILL_MOE_PHASE=smoke
bash "$ROOT/experiments/collection.sbatch"
source /etc/profile.d/modules.sh
module load Singularity/3.5.2-GCC-5.4.0-2.26
IMAGE="${SKILL_MOE_IMAGE:-/data/project/nlplabs/singularity_images/vllm.sif}"
singularity exec --cleanenv --bind "$ROOT:/workspace" "$IMAGE" \
  python3 /workspace/experiments/validate_routed.py /workspace/experiments/runs/routed-primary --smoke
python3 - "$RUN" <<'PY' > "$RUN/smoke-resume.before.json"
import hashlib, json, sys
from pathlib import Path
run = Path(sys.argv[1])
files = sorted((run / 'stages').glob('smoke-*.jsonl')) + [run / 'smoke-records.json', run / 'smoke-routes.json']
print(json.dumps({str(p.relative_to(run)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}, sort_keys=True))
PY
bash "$ROOT/experiments/collection.sbatch"
python3 - "$RUN" <<'PY'
import hashlib, json, sys
from pathlib import Path
run = Path(sys.argv[1])
before = json.loads((run / 'smoke-resume.before.json').read_text())
after = {name: hashlib.sha256((run / name).read_bytes()).hexdigest() for name in before}
if before != after:
    raise SystemExit('Smoke resume changed cached responses or routing')
print('SMOKE_RESUME_VERIFIED: cached responses, routing and final records are byte-identical')
PY
