#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(dirname -- "$script_dir")
packages_dir=${SCOTTYRL_PACKAGES_DIR:-/8tssd1/kchenbf/packages}
cache_dir=${SCOTTYRL_CACHE_DIR:-/8tssd1/kchenbf/cache/scottyrl}
backend_dir=$packages_dir/scottyrl-local
skyrl_dir=$backend_dir/SkyRL
image=$backend_dir/cuda12.8.1-ubuntu22.04-skyrl.sif
apptainer=$packages_dir/apptainer-1.5.5/bin/apptainer
uv=$packages_dir/uv/uv
state_dir=${SKYRL_LOCAL_STATE_DIR:-$repo_dir/runs/skyrl-local}
model=Qwen/Qwen3.5-4B
model_dir=${SCOTTYRL_MODEL_DIR:-/8tssd1/kchenbf/models/Qwen3.5-4B}
tinker_port=${SKYRL_LOCAL_PORT:-9000}
eval_port=${SKYRL_LOCAL_EVAL_PORT:-8000}

start_local_postgres() {
    local profile_state=$1
    local pg_bin=$packages_dir/scottyrl-postgresql/bin
    local state_hash
    state_hash=$(printf '%s' "$profile_state" | sha256sum)
    local pg_dir=${SKYRL_LOCAL_PG_ROOT:-/var/tmp/scottyrl-$(id -u)}/${state_hash:0:12}
    local socket_dir=$pg_dir/socket
    pg_state=$pg_dir/data
    pg_ctl=$pg_bin/pg_ctl

    if [[ ! -x $pg_ctl ]]; then
        printf 'PostgreSQL binaries are missing in %s\n' "$pg_bin" >&2
        return 1
    fi
    install -d -m 700 -- "$pg_dir" "$socket_dir"
    exec {pg_lock}>"$pg_dir/launcher.lock"
    if ! flock -n "$pg_lock"; then
        printf 'A local server is already using %s\n' "$pg_dir" >&2
        return 1
    fi

    if [[ ! -f $pg_state/PG_VERSION ]]; then
        "$pg_bin/initdb" -D "$pg_state" --locale=C --encoding=UTF8 \
            --auth-local=peer --auth-host=reject --no-instructions {pg_lock}>&-
    fi
    if ! "$pg_ctl" -D "$pg_state" status >/dev/null; then
        "$pg_ctl" -D "$pg_state" -l "$pg_dir/postgresql.log" -w \
            -o "-h '' -k '$socket_dir' -c unix_socket_permissions=0700" start {pg_lock}>&-
        trap '"$pg_ctl" -D "$pg_state" -m fast -w stop >/dev/null' EXIT
    fi
    database_url="postgresql://$(id -un)@/postgres?host=$socket_dir"
    container+=(--bind "$socket_dir")
    printf 'SkyRL database logs: %s/postgresql.log\n' "$pg_dir"
}

usage() {
    cat <<'EOF'
Usage: local.sh setup | check | client <uv-run arguments...>
       local.sh train-server <sync|async|textcraft> [absolute-model-path]
       local.sh eval-server [adapter-directory]
EOF
}

action=${1:-help}
case "$action" in
    -h|--help|help) usage; exit 0 ;;
    setup|check|client|train-server|eval-server) shift ;;
    *) usage >&2; exit 2 ;;
esac

export HF_HOME=$cache_dir/hf-local
export HF_HUB_OFFLINE=1
export UV_CACHE_DIR=$cache_dir/uv
export UV_LINK_MODE=copy
export UV_PYTHON_INSTALL_DIR=$packages_dir/scottyrl-python
export UV_PROJECT_ENVIRONMENT=$packages_dir/scottyrl-client/.venv
export NO_PROXY="localhost,127.0.0.1,::1${NO_PROXY:+,$NO_PROXY}"
export no_proxy=$NO_PROXY
mkdir -p "$HF_HOME" "$UV_CACHE_DIR" "$cache_dir/tmp"

if [[ ! -f $model_dir/config.json || ! -f $model_dir/model.safetensors.index.json ]]; then
    printf 'Missing the local Qwen model files in %s\n' "$model_dir" >&2
    exit 1
fi
model_dir=$(realpath -- "$model_dir")
model_revision=$(git -C "$model_dir" rev-parse HEAD 2>/dev/null || printf '%040d' 0)
model_cache=$HF_HOME/hub/models--Qwen--Qwen3.5-4B
mkdir -p "$model_cache/refs" "$model_cache/snapshots"
model_snapshot=$model_cache/snapshots/$model_revision
if [[ $(readlink "$model_snapshot" || :) != "$model_dir" ]]; then
    ln -sfnT "$model_dir" "$model_snapshot"
fi
model_ref=$model_cache/refs/main
if [[ ! -f $model_ref || $(cat "$model_ref") != "$model_revision" || $(wc -c < "$model_ref") != 40 ]]; then
    temp_ref=$(mktemp "$model_ref.XXXXXX")
    printf '%s' "$model_revision" > "$temp_ref"
    mv -f -- "$temp_ref" "$model_ref"
fi

if [[ $action == client ]]; then
    cd "$repo_dir"
    export TINKER_BASE_URL="http://127.0.0.1:$tinker_port"
    exec "$uv" run --locked --python 3.12 "$@"
fi

if [[ ! -x $apptainer ]]; then
    printf 'Apptainer executable missing at %s\n' "$apptainer" >&2
    exit 1
fi

export APPTAINER_CACHEDIR=$cache_dir/apptainer
export APPTAINER_TMPDIR=$cache_dir/tmp
export APPTAINERENV_PREPEND_PATH="$backend_dir/.venv/bin:$packages_dir/uv"
export APPTAINERENV_CUDA_HOME=/usr/local/cuda
export APPTAINERENV_CUDA_DEVICE_ORDER=PCI_BUS_ID
export APPTAINERENV_HF_HOME=$HF_HOME
export APPTAINERENV_UV_CACHE_DIR=$UV_CACHE_DIR
export APPTAINERENV_UV_LINK_MODE=$UV_LINK_MODE
export APPTAINERENV_UV_PROJECT_ENVIRONMENT=$backend_dir/.venv
export APPTAINERENV_UV_PYTHON_INSTALL_DIR=$UV_PYTHON_INSTALL_DIR
export APPTAINERENV_XDG_CACHE_HOME=$cache_dir/xdg
export APPTAINERENV_XDG_CONFIG_HOME=$cache_dir/config
export APPTAINERENV_FLASHINFER_WORKSPACE_BASE=$cache_dir/flashinfer
export APPTAINERENV_TILELANG_CACHE_DIR=$cache_dir/tilelang
export APPTAINERENV_TRITON_CACHE_DIR=$cache_dir/triton
export APPTAINERENV_TORCHINDUCTOR_CACHE_DIR=$cache_dir/torchinductor
export APPTAINERENV_TORCH_EXTENSIONS_DIR=$cache_dir/torch-extensions
export APPTAINERENV_MEGATRON_CONFIG_LOCK_DIR=$cache_dir/megatron-locks
export APPTAINERENV_SKYRL_REPO_ROOT=$skyrl_dir
export APPTAINERENV_RAY_RUNTIME_ENV_HOOK=ray._private.runtime_env.uv_runtime_env_hook.hook
export APPTAINERENV_RAY_USAGE_STATS_ENABLED=0
export APPTAINERENV_VLLM_NO_USAGE_STATS=1
for name in HF_HUB_OFFLINE CUDA_VISIBLE_DEVICES; do
    if [[ -v $name ]]; then
        export "APPTAINERENV_$name=${!name}"
    fi
done

container=("$apptainer" exec --cleanenv --no-mount home --bind "$packages_dir,$cache_dir,$repo_dir"
    --bind "$model_dir:$model_dir:ro"
    --env "TMPDIR=$cache_dir/tmp")

if [[ $action == setup ]]; then
    for name in HTTP_PROXY HTTPS_PROXY ALL_PROXY NO_PROXY http_proxy https_proxy all_proxy no_proxy; do
        if [[ -v $name ]]; then
            export "APPTAINERENV_$name=${!name}"
        fi
    done
    mkdir -p "$backend_dir"
    if [[ ! -f $image ]]; then
        "$apptainer" build --fakeroot --mksquashfs-args '-processors 8' "$image" "$script_dir/local.def"
    fi
    revision=$(cd "$script_dir" && python3 -c 'import local_config as s; print(s.SKYRL_GIT_URL, s.SKYRL_COMMIT)')
    read -r git_url commit <<< "$revision"
    if [[ ! -d $skyrl_dir/.git ]]; then
        git init --quiet "$skyrl_dir"
    fi
    if ! git -C "$skyrl_dir" cat-file -e "$commit^{commit}" 2>/dev/null; then
        git -C "$skyrl_dir" fetch --depth=1 "$git_url" "$commit"
    fi
    git -C "$skyrl_dir" checkout --detach "$commit"
    "${container[@]}" --pwd "$skyrl_dir" "$image" "$uv" sync --locked --python 3.12 --extra tinker --extra megatron
    cd "$repo_dir"
    exec "$uv" sync --locked --python 3.12
fi

# The pinned FA2 wheel also exposes an optional FA4 module that fails to import
# with the locked CUTLASS. Hide that module in this A800 container only.
mkdir -p "$cache_dir/empty"
fa4_dir=$backend_dir/.venv/lib/python3.12/site-packages/flash_attn/cute
# Ray and its vLLM workers also talk over the node IP, outside the loopback bypass.
container=(env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY -u http_proxy -u https_proxy -u all_proxy
    "${container[@]}" --nv --pwd "$skyrl_dir" --bind "$cache_dir/empty:$fa4_dir:ro")

case "$action" in
    check)
        exec "${container[@]}" "$image" "$backend_dir/.venv/bin/python" -c '
from pathlib import Path
import torch, vllm, flash_attn, transformer_engine.pytorch, megatron.core, megatron.bridge
from huggingface_hub import snapshot_download

model_path = Path(snapshot_download("Qwen/Qwen3.5-4B", local_files_only=True)).resolve()
print(f"Local model: {model_path}", flush=True)
assert torch.cuda.is_available()
for i in range(torch.cuda.device_count()):
    q = torch.ones((1, 8, 1, 64), device=f"cuda:{i}", dtype=torch.bfloat16)
    result = flash_attn.flash_attn_func(q, q, q, causal=True)
    assert torch.equal(result, q)
    print(torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i))
print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, vLLM {vllm.__version__}")'
        ;;
    train-server)
        profile=${1:-}
        case "$profile" in
            sync|async|textcraft) ;;
            *) usage >&2; exit 2 ;;
        esac
        base_model=${2:-$model}
        if [[ $# -gt 2 || ( $base_model != "$model" && ${base_model%/} != "$model_dir" ) ]]; then
            printf 'The base model must be %s or its mounted directory %s\n' "$model" "$model_dir" >&2
            exit 2
        fi
        settings=$(cd "$script_dir" && python3 -c '
import json, sys
from local_config import local_backend_config
print(json.dumps(local_backend_config(sys.argv[1])))' "$profile")
        profile_state=$state_dir/$profile
        mkdir -p "$profile_state"/{checkpoints,database}
        profile_state=$(realpath -- "$profile_state")
        container+=(--bind "$profile_state")
        database_url="sqlite:///$profile_state/database/tinker.db"
        db_backend=${SKYRL_LOCAL_DB_BACKEND:-}
        session_args=()
        if [[ $profile == textcraft ]]; then
            db_backend=${db_backend:-postgresql}
            # Keep the model loaded through transient gaps in client heartbeats.
            session_args=(--session-timeout-sec 900)
        fi
        db_backend=${db_backend:-sqlite}
        case $db_backend in
            sqlite) ;;
            postgresql) start_local_postgres "$profile_state" ;;
            *) printf 'SKYRL_LOCAL_DB_BACKEND must be sqlite or postgresql\n' >&2; exit 2 ;;
        esac
        printf 'SkyRL %s database backend: %s\n' "$profile" "$db_backend"
        launch=("${container[@]}" "$image" "$uv" run --no-sync --extra tinker --extra megatron
            -m skyrl.tinker.api --host 127.0.0.1 --port "$tinker_port" --backend megatron
            --base-model "$base_model" --checkpoints-base "$profile_state/checkpoints"
            --database-url "$database_url" --backend-config "$settings" "${session_args[@]}")
        if [[ $db_backend == postgresql ]]; then
            "${launch[@]}" {pg_lock}>&-
        else
            exec "${launch[@]}"
        fi
        ;;
    eval-server)
        adapter_options=()
        if [[ $# -gt 0 ]]; then
            adapter=$(realpath -- "$1")
            if [[ ! -f $adapter/adapter_config.json || ! -f $adapter/adapter_model.safetensors ]]; then
                printf 'Missing adapter files in %s\n' "$adapter" >&2
                exit 1
            fi
            container+=(--bind "$adapter")
            adapter_options=(--lora-modules "a3=$adapter")
        fi
        exec "${container[@]}" "$image" "$backend_dir/.venv/bin/vllm" serve "$model" \
            --host 127.0.0.1 --port "$eval_port" --data-parallel-size "${SKYRL_EVAL_GPUS:-2}" \
            --served-model-name "$model" \
            --enable-lora --max-lora-rank 32 "${adapter_options[@]}" \
            --limit-mm-per-prompt '{"image":0,"video":0}' --max-model-len 65000 \
            --max-num-seqs 64 --max-num-batched-tokens 8192 \
            --gpu-memory-utilization "${SKYRL_GPU_MEMORY_UTILIZATION:-0.75}" \
            --enable-prefix-caching --gdn-prefill-backend triton \
            --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' --generation-config vllm
        ;;
esac
