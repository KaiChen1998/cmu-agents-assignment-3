# Local SkyRL on NVIDIA GPUs

The local launcher runs the pinned SkyRL backend under Apptainer. Its separate Python 3.12 client environment installs this `scottyrl` checkout in editable mode and connects it to a Tinker server on `127.0.0.1:9000`.

## Setup

From the assignment repository root, use the existing installations in `/8tssd1/kchenbf/packages` and cache in `/8tssd1/kchenbf/cache/scottyrl`. Set `SCOTTYRL_PACKAGES_DIR` and `SCOTTYRL_CACHE_DIR` to use different directories. The package directory should contain `uv/uv` and `apptainer-1.5.5/bin/apptainer`.

```bash
skyrl_tinker_modal/local.sh setup
skyrl_tinker_modal/local.sh check
skyrl_tinker_modal/local.sh client pytest -q
```

Setup builds the Ubuntu 22.04/CUDA 12.8.1 image without root, checks out the assignment's SkyRL revision, and installs both locked environments. It needs network access for software installation. The launcher sets `HF_HUB_OFFLINE=1` and resolves `Qwen/Qwen3.5-4B` to `/8tssd1/kchenbf/models/Qwen3.5-4B/` through a cache symlink. Set `SCOTTYRL_MODEL_DIR` to use a different local copy of the same model. The public suite reports 13 failures on the starter checkout while the assignment implementations are still pending.

On the A800, the launcher uses FlashAttention 2. The locked wheel's optional FlashAttention 4 module is masked in the container because it fails to import with the locked CUTLASS version.

## Training

Start one server in a terminal, then run the matching training command in a second terminal. Model initialization and kernel compilation can take several minutes. Stop the server with Ctrl-C when switching profiles. The launcher stores each profile's checkpoint files and SQLite database under `runs/skyrl-local/<profile>/`. Use the same profile when resuming its run.

| Profile | Parts | Default GPU placement |
|---|---|---|
| `sync` | 2 and 4.1 | Two GPUs shared by training and sampling |
| `async` | 3 and 4.3 | One training GPU and one sampling GPU |
| `textcraft` | 5 | One training GPU and three sampling GPUs |

```bash
# Terminal 1
skyrl_tinker_modal/local.sh train-server sync

# Terminal 2
skyrl_tinker_modal/local.sh client python scripts/train_sync.py \
    --config configs/p2b_number_search_grpo.yaml
```

For `async` and `textcraft`, use `scripts/train_async.py` and the corresponding assignment YAML. `local.sh client` sets `TINKER_BASE_URL` automatically. `SKYRL_LOCAL_PORT` can override port 9000 and must match in both terminals.

If your YAML sets `model.base_model` to the absolute model directory, pass that same path when starting the server. Include the trailing slash if it appears in the YAML. SkyRL compares the model names as strings and loads weights from the read-only local mount with Hugging Face offline mode enabled.

```bash
skyrl_tinker_modal/local.sh train-server sync /8tssd1/kchenbf/models/Qwen3.5-4B/
```

Set `CUDA_VISIBLE_DEVICES` on the server command to choose GPUs. To use four GPUs for synchronous Number Search, set `SKYRL_TRAIN_GPUS=4`. To use four for asynchronous Number Search, set `SKYRL_INFERENCE_GPUS=3` so one GPU trains and three sample. The local vLLM memory fraction is `0.70` for `sync` and `0.75` for the two split profiles. Set `SKYRL_GPU_MEMORY_UTILIZATION` to override it based on current free memory. vLLM measures this fraction against total device memory.

## TextCraft evaluation and export

Find the model and snapshot IDs in `final_sampler_path` in `runs/p5_textcraft_grpo.checkpoints.json`. The archive is stored under `runs/skyrl-local/textcraft/checkpoints/<model-id>/sampler_weights/`.

```bash
# Set these from final_sampler_path.
model_id=...
snapshot=...
mkdir -p runs/p5_adapter
tar -xf "runs/skyrl-local/textcraft/checkpoints/$model_id/sampler_weights/$snapshot.tar.gz" \
    -C runs/p5_adapter
```

Stop the training server to free its GPUs, then start the evaluation server. It serves both the base model and the adapter on the local OpenAI-compatible completions endpoint.

```bash
# Terminal 1
skyrl_tinker_modal/local.sh eval-server runs/p5_adapter

# Terminal 2
skyrl_tinker_modal/local.sh client python scripts/evaluate_checkpoint.py \
    --config configs/p5_textcraft_grpo.yaml --server http://127.0.0.1:8000/v1 --model a3 --k 4
```

Use `--model Qwen/Qwen3.5-4B` for the base model and `--tasks data/textcraft_val_hard.jsonl` for the hard split. Use `SKYRL_LOCAL_EVAL_PORT` to override 8000 or `SKYRL_EVAL_GPUS` to override the default of two GPUs. Omit the adapter directory to serve the base model alone.

Course submission still calls for publishing the Part 5 adapter. After Hugging Face login, the existing exporter accepts the extracted local adapter. The submission script reads the generated `hf_model_id` from the same checkpoint manifest.

```bash
skyrl_tinker_modal/local.sh client env HF_HUB_OFFLINE=0 hf auth login
skyrl_tinker_modal/local.sh client env HF_HUB_OFFLINE=0 python scripts/export_checkpoint.py \
    --run p5_textcraft_grpo --from-dir runs/p5_adapter
```
