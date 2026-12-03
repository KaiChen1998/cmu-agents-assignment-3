#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

launcher=./skyrl_tinker_modal/local.sh
run_name=p5_textcraft_grpo
config=configs/$run_name.yaml
base_model=Qwen/Qwen3.5-4B
eval_server="http://127.0.0.1:${SKYRL_LOCAL_EVAL_PORT:-8000}/v1"
eval_dir=runs/p5_eval
export SCOTTYRL_MODEL_DIR=/8tssd1/kchenbf/models/Qwen3.5-4B
export SKYRL_LOCAL_STATE_DIR="${SKYRL_LOCAL_STATE_DIR:-$PWD/runs_ckpts}"

usage() {
    cat <<'EOF'
Part 5 on local GPUs

Finish any previous run and stop its server before starting Part 5.

1. Terminal 1    ./part5.sh train-server
2. Terminal 2    ./part5.sh train
3. After training, stop the training server with Ctrl+C in terminal 1.
4. Terminal 1    ./part5.sh eval-server
5. Terminal 2    ./part5.sh eval
6. Stop the evaluation server to free its GPUs. When ready to publish run
                 ./part5.sh hf-login
                 ./part5.sh export

The train-server command uses GPUs 0,1,2,3 with one training GPU and three
sampling GPUs. The eval-server command uses GPUs 2,3 and extracts the final
adapter from disk. Eval results are written to runs/p5_eval/.

New runs use PostgreSQL on the training host. To serve a checkpoint from the
previous SQLite backend, start with SKYRL_LOCAL_DB_BACKEND=sqlite.
To resume training, run ./part5.sh train --set train.resume=true.
EOF
}

prepare_adapter() {
    "$launcher" client python - "$run_name" <<'PY'
import json
import os
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.export_checkpoint import safe_extract, validate_adapter

manifest = Path("runs") / f"{sys.argv[1]}.checkpoints.json"
if not manifest.is_file():
    raise SystemExit(f"Checkpoint manifest is missing: {manifest}")
snapshot_path = json.loads(manifest.read_text()).get("final_sampler_path")
match = re.fullmatch(r"tinker://([\w-]+)/([\w-]+)", snapshot_path or "")
if not match:
    raise SystemExit(f"No usable final sampler path in {manifest}")
model_id, snapshot = match.groups()
adapter = Path("runs/p5_adapter") / model_id / snapshot
if not adapter.is_dir():
    state_dir = Path(os.environ["SKYRL_LOCAL_STATE_DIR"])
    archive = state_dir / "textcraft/checkpoints" / model_id / "sampler_weights" / f"{snapshot}.tar.gz"
    if not archive.is_file():
        raise SystemExit(f"Sampler archive is missing: {archive}")
    adapter.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".extract-", dir=adapter.parent) as directory:
        extracted = Path(directory) / "adapter"
        extracted.mkdir()
        safe_extract(archive, extracted)
        validate_adapter(extracted, from_archive=True)
        try:
            extracted.rename(adapter)
        except OSError:
            if not adapter.is_dir():
                raise
validate_adapter(adapter, from_archive=True)
print(adapter.resolve())
PY
}

evaluate_one() {
    local model=$1 tasks=$2 result=$3
    local log=$eval_dir/$result.log
    "$launcher" client python scripts/evaluate_checkpoint.py \
        --config "$config" --server "$eval_server" \
        --model "$model" --tasks "$tasks" --k 4 | tee "$log"

    # Rollout warnings can appear before the evaluator's JSON on stdout.
    python3 - "$log" "$eval_dir/$result.json" <<'PY'
import json
import sys
from pathlib import Path

log = Path(sys.argv[1]).read_text()
result = json.loads(log[log.rfind("\n{") + 1:])
Path(sys.argv[2]).write_text(json.dumps(result, indent=2) + "\n")
PY
}

action=${1:-help}
if (( $# )); then
    shift
fi
case "$action" in
    train-server)
        CUDA_VISIBLE_DEVICES=0,1,2,3 SKYRL_TRAIN_GPUS=1 SKYRL_INFERENCE_GPUS=3 \
            exec "$launcher" train-server textcraft "$base_model"
        ;;
    train)
        exec "$launcher" client python scripts/train_async.py --config "$config" "$@"
        ;;
    eval-server)
        adapter=$(prepare_adapter)
        CUDA_VISIBLE_DEVICES=2,3 SKYRL_EVAL_GPUS=2 exec "$launcher" eval-server "$adapter"
        ;;
    eval)
        mkdir -p "$eval_dir"
        evaluate_one a3 data/textcraft_val.jsonl adapter_medium
        evaluate_one a3 data/textcraft_val_hard.jsonl adapter_hard
        evaluate_one "$base_model" data/textcraft_val.jsonl base_medium
        evaluate_one "$base_model" data/textcraft_val_hard.jsonl base_hard
        ;;
    hf-login)
        exec "$launcher" client env HF_HUB_OFFLINE=0 hf auth login
        ;;
    export)
        adapter=$(prepare_adapter)
        model_id=$(basename -- "$(dirname -- "$adapter")")
        snapshot=${adapter##*/}
        exec "$launcher" client env HF_HUB_OFFLINE=0 python scripts/export_checkpoint.py \
            --run "$run_name" --from-dir "$adapter" --model-path "tinker://$model_id/$snapshot" "$@"
        ;;
    -h|--help|help)
        usage
        ;;
    *)
        usage >&2
        exit 2
        ;;
esac
