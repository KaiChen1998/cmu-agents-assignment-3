"""Local deployment profiles based on the assignment's Modal launchers."""

import os

# Upstream 125cb814 plus Megatron output ordering and adapter-only sampler saves.
SKYRL_GIT_URL = "https://github.com/adityasoni9998/SkyRL.git"
SKYRL_COMMIT = "491e1329c314ef43818fb6824d9f2ae61883416c"

BASE_BACKEND_CONFIG = {
    "trainer.placement.policy_num_nodes": 1,
    "trainer.policy.megatron_config.tensor_model_parallel_size": 1,
    "trainer.policy.megatron_config.pipeline_model_parallel_size": 1,
    "trainer.policy.megatron_config.context_parallel_size": 1,
    "trainer.policy.language_model_only": True,
    "generator.inference_engine.language_model_only": True,
    "trainer.policy.megatron_config.lora_config.merge_lora": False,
    "trainer.policy.optimizer_config.max_grad_norm": 1.0,
    "trainer.policy.optimizer_config.adam_betas": [0.9, 0.95],
    "trainer.policy.optimizer_config.weight_decay": 0.0,
    "trainer.use_expandable_segments": True,
    "trainer.max_tokens_per_microbatch": 32768,
    "generator.inference_engine.max_num_batched_tokens": 50000,
    "generator.inference_engine.max_num_seqs": 256,
    "generator.inference_engine.enable_prefix_caching": True,
    "generator.inference_engine.enforce_eager": False,
    "generator.inference_engine.engine_init_kwargs.gdn_prefill_backend": "triton",
    "generator.inference_engine.engine_init_kwargs.compilation_config": {
        "cudagraph_mode": "FULL_DECODE_ONLY"
    },
    "generator.inference_engine.use_expandable_segments": False,
    "generator.inference_engine.enable_ray_prometheus_stats": True,
    "generator.inference_engine.engine_init_kwargs.enable_mfu_metrics": True,
}

def colocated(num_gpus: int) -> dict:
    """Placement keys for training and sampling SHARING the same `num_gpus`.

    SkyRL puts the vLLM engines to sleep while a training request runs and
    wakes them when new weights are published, so every GPU works in both
    phases. This suits synchronous training, where the two phases never
    overlap. SkyRL requires the training and inference GPU counts to match.
    """
    return {
        "trainer.placement.colocate_all": True,
        "trainer.placement.policy_num_gpus_per_node": num_gpus,
        "generator.inference_engine.num_engines": num_gpus,
    }


def split(train_gpus: int, inference_gpus: int) -> dict:
    """Placement keys for training and sampling on SEPARATE GPUs.

    Sampling requests go straight to the vLLM engines while training runs, so
    rollouts and updates overlap. Asynchronous training needs this; it also
    suits workloads dominated by long rollouts.
    """
    return {
        "trainer.placement.colocate_all": False,
        "trainer.placement.policy_num_gpus_per_node": train_gpus,
        "generator.inference_engine.num_engines": inference_gpus,
    }


NUMBER_SEARCH_SYNC = {
    **BASE_BACKEND_CONFIG,
    **colocated(num_gpus=2),
    "trainer.logprobs_chunk_size": 1024,
    "trainer.fused_lm_head_logprob": True,
    "generator.inference_engine.gpu_memory_utilization": 0.7,
    "generator.inference_engine.engine_init_kwargs.max_model_len": 32768,
}

NUMBER_SEARCH_ASYNC = {
    **BASE_BACKEND_CONFIG,
    **split(train_gpus=1, inference_gpus=1),
    "trainer.logprobs_chunk_size": 1024,
    "trainer.fused_lm_head_logprob": True,
    "generator.inference_engine.gpu_memory_utilization": 0.85,
    "generator.inference_engine.engine_init_kwargs.max_model_len": 32768,
}

TEXTCRAFT = {
    **BASE_BACKEND_CONFIG,
    **split(train_gpus=1, inference_gpus=3),
    "trainer.fused_lm_head_logprob": True,
    "generator.inference_engine.gpu_memory_utilization": 0.85,
    "generator.inference_engine.engine_init_kwargs.max_model_len": 65000,
}


def local_backend_config(profile: str) -> dict:
    """Return a deployment profile with optional local GPU allocation overrides."""
    config = {
        "sync": NUMBER_SEARCH_SYNC,
        "async": NUMBER_SEARCH_ASYNC,
        "textcraft": TEXTCRAFT,
    }[profile]
    train_key = "trainer.placement.policy_num_gpus_per_node"
    inference_key = "generator.inference_engine.num_engines"
    memory_key = "generator.inference_engine.gpu_memory_utilization"
    train_gpus = int(os.environ.get("SKYRL_TRAIN_GPUS", config[train_key]))
    default_inference = train_gpus if profile == "sync" else config[inference_key]
    inference_gpus = int(os.environ.get("SKYRL_INFERENCE_GPUS", default_inference))
    memory_fraction = float(os.environ.get("SKYRL_GPU_MEMORY_UTILIZATION", min(config[memory_key], 0.75)))
    if train_gpus < 1 or inference_gpus < 1:
        raise ValueError("Training and inference each require at least one GPU")
    if profile == "sync" and inference_gpus != train_gpus:
        raise ValueError("Synchronous training and inference must share the same GPU count")
    if not 0 < memory_fraction <= 1:
        raise ValueError("SKYRL_GPU_MEMORY_UTILIZATION must be greater than zero and at most one")
    return {**config, train_key: train_gpus, inference_key: inference_gpus, memory_key: memory_fraction}
