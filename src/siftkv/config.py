#!/usr/bin/env python
# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional, List, Dict


LOCAL_MODEL_ROOT = Path(
    os.environ.get(
        "SIFTKV_MODEL_ROOT",
        Path(__file__).resolve().parents[2] / "checkpoints",
    )
)


def resolve_local_model_path(model: str) -> str:
    """Prefer an existing local model directory for a Hub identifier."""
    path = Path(model)
    if path.exists():
        return str(path)
    local_path = LOCAL_MODEL_ROOT / path.name
    return str(local_path) if local_path.exists() else model


@dataclass
class SiftKVConfig:
    enabled: bool = False
    wave_token_capacity: int = 2048
    suffix_arena_pages: int = 4096
    block_size: int = 16
    policy: Literal["retain_frontier", "store_all", "recompute_winners"] = "retain_frontier"
    executor: Literal["layer_streamed_flashinfer", "hf_sdpa"] = "layer_streamed_flashinfer"
    continuation_ledger: bool = True
    ancestry_coalescing: bool = True
    flashinfer_workspace_mb: int = 128
    canonical_fixed_shape: bool = False
    fixed_linear_rows: int = 4096
    tie_refinement_policy: Literal["full_fallback", "boundary_only"] = "full_fallback"
    exact_refiner: Literal["trie", "native"] = "trie"
    boundary_refinement_width: int = 4
    reference_linear_rows: int | None = None
    direct_combined_attention: bool = False
    paged_root_attention: bool = False
    stream_suffix_payload: bool = True
    trie_payload_min_candidates: int = 64
    exact_first_materialization: Literal["kv", "token_only"] = "kv"
    # Optional exact verifier batch cap for constrained devices.
    # None preserves the native scheduler batch shape.
    exact_score_batch_tokens: int | None = None
    continuation_payload_budget_gb: float = 4.0
    payload_backend: Literal["torch", "lmcache"] = "torch"
    lmcache_capacity_gb: float = 8.0

    def __post_init__(self):
        if self.wave_token_capacity <= 0:
            raise ValueError("SiftKV wave_token_capacity must be positive")
        if self.suffix_arena_pages <= 0 or self.block_size <= 0:
            raise ValueError("SiftKV arena geometry must be positive")
        if self.flashinfer_workspace_mb <= 0:
            raise ValueError("SiftKV FlashInfer workspace must be positive")
        if self.fixed_linear_rows <= 0:
            raise ValueError("SiftKV fixed_linear_rows must be positive")
        if self.boundary_refinement_width <= 0:
            raise ValueError("SiftKV boundary_refinement_width must be positive")
        if self.reference_linear_rows is not None and self.reference_linear_rows <= 0:
            raise ValueError("SiftKV reference_linear_rows must be positive")
        if self.lmcache_capacity_gb <= 0:
            raise ValueError("LMCache capacity must be positive")
        if self.continuation_payload_budget_gb <= 0:
            raise ValueError("SiftKV continuation payload budget must be positive")
        if (
            self.exact_score_batch_tokens is not None
            and self.exact_score_batch_tokens <= 0
        ):
            raise ValueError("exact score batch token cap must be positive")
        if self.trie_payload_min_candidates <= 0:
            raise ValueError("trie payload candidate threshold must be positive")
        if self.exact_first_materialization not in {"kv", "token_only"}:
            raise ValueError(
                "exact-first materialization must be kv or token_only"
            )
        if self.payload_backend == "lmcache" and self.policy != "store_all":
            raise ValueError(
                "LMCache baseline requires score-agnostic store-all materialization"
            )
        if self.exact_refiner not in {"trie", "native"}:
            raise ValueError(f"unknown SiftKV exact_refiner: {self.exact_refiner}")
        if (
            self.tie_refinement_policy == "boundary_only"
            and not self.canonical_fixed_shape
        ):
            raise ValueError(
                "boundary-only tie refinement is restricted to canonical "
                "fixed-shape diagnostics"
            )

@dataclass
class SearchConfig:
    """Configuration for search strategies that can vary per request."""
    
    # Search approach
    approach: Literal["beam_search", "best_of_n", "dvts", "dynamic_branching", "vg_search"] = "beam_search"
    
    # Generation parameters for search
    temperature: float = 0.8
    top_p: float = 1.0
    max_tokens: int = 2048
    stop: Optional[str] = "\n\n"
    
    # Beam search specific parameters
    beam_width: int = 4
    num_iterations: int = 40
    lookahead: int = 0
    n: int = 8  # Number of beams to maintain
    
    # Best of N specific parameters (for future use)
    num_samples: int = 4  # Number of samples for best_of_n
    
    # System prompt and chat template
    system_prompt: str = "Solve the following math problem efficiently and clearly:\n\n- For simple problems (2 steps or fewer):\nProvide a concise solution with minimal explanation.\n\n- For complex problems (3 steps or more):\nUse this step-by-step format:\n\n## Step 1: [Concise description]\n[Brief explanation and calculations]\n\n## Step 2: [Concise description]\n[Brief explanation and calculations]\n\n...\n\nRegardless of the approach, always conclude with:\n\nTherefore, the final answer is: $\\boxed{answer}$. I hope it is correct.\n\nWhere [answer] is just the final number or expression that solves the problem."
    # system_prompt: str = "Please reason step by step, and put your final answer within \\boxed{}."
    custom_chat_template: Optional[str] = None
    
    # Aggregation strategy for scores
    agg_strategy: str = "last"  # Options: "last", "min", "prod", "mean"
    
    # Filtering options
    filter_duplicates: bool = False
    sort_completed: bool = False
    
    # Batch processing
    batch_size: int = 1  # Number of problems to process at once (1 = sequential processing)
    
    def __post_init__(self):
        """Validate configuration after initialization."""
        if self.approach == "beam_search":
            if self.batch_size != 1:
                raise ValueError("batch_size should be 1 for beam_search")
            if self.n % self.beam_width != 0:
                raise ValueError("n should be a multiple of beam_width")
        elif self.approach == "best_of_n":
            if self.num_samples <= 0:
                raise ValueError("num_samples should be positive for best_of_n")
                
    def copy(self, **kwargs):
        """Create a copy of the search config with optional overrides."""
        import copy
        new_config = copy.deepcopy(self)
        for key, value in kwargs.items():
            if hasattr(new_config, key):
                setattr(new_config, key, value)
        new_config.__post_init__()  # Re-validate
        return new_config


@dataclass
class FastTTSConfig:
    """Configuration for FastTTS test time search.
    
    quantization options: None (default), 'awq', 'gptq', 'squeezellm', etc. See vLLM docs for supported quantization types.
    """
    
    # Model paths
    generator_vllm_config: Optional[Dict] = field(default_factory=lambda: {
        "model": "Qwen/Qwen2.5-Math-1.5B-Instruct",
        "max_model_len": 4096,
        "gpu_memory_utilization": 0.45,
        "tensor_parallel_size": 1,
        "enable_prefix_caching": True,
        "seed": 42,
        "enable_chunked_prefill": False,
        "disable_log_stats": False,
    })
    verifier_vllm_config: Optional[Dict] = field(default_factory=lambda: {
        "model": "Skywork/Skywork-o1-Open-PRM-Qwen-2.5-1.5B",
        "max_model_len": 4096,
        "gpu_memory_utilization": 0.45,
        "tensor_parallel_size": 1,
        "enable_prefix_caching": True,
        "seed": 42,
        "disable_log_stats": False,
    })
    
    # Global generation parameters (can be overridden by SearchConfig)
    temperature: float = 0.8
    top_p: float = 1.0
    max_tokens: int = 2048
    
    # System prompt and chat template (used as defaults for SearchConfig)
    system_prompt: str = "Solve the following math problem efficiently and clearly:\n\n- For simple problems (2 steps or fewer):\nProvide a concise solution with minimal explanation.\n\n- For complex problems (3 steps or more):\nUse this step-by-step format:\n\n## Step 1: [Concise description]\n[Brief explanation and calculations]\n\n## Step 2: [Concise description]\n[Brief explanation and calculations]\n\n...\n\nRegardless of the approach, always conclude with:\n\nTherefore, the final answer is: $\\boxed{answer}$. I hope it is correct.\n\nWhere [answer] is just the final number or expression that solves the problem."
    custom_chat_template: Optional[str] = None
    
    # Default search configuration
    search_config: SearchConfig = field(default_factory=SearchConfig)
    
    # Optimization
    spec_beam_extension: bool = False  # Enable speculative beam extension for better performance
    offload_enabled: bool = False  # Enable offloading for memory management
    prefix_aware_scheduling: bool = False  # Enable prefix-aware scheduling for request batching
    apc_ledger: bool = False  # APC comparison with exact fallback for STEP PRMs
    native_step_ledger: bool = False  # Whole-prompt APC plus suffix STEP scores
    siftkv: SiftKVConfig = field(default_factory=SiftKVConfig)
    
    def __post_init__(self):
        """Validate configuration after initialization."""
        for model_config in (
            self.generator_vllm_config,
            self.verifier_vllm_config,
        ):
            if model_config and "model" in model_config:
                model_config["model"] = resolve_local_model_path(
                    model_config["model"]
                )
        # Ensure default search config uses global parameters
        if self.search_config.temperature != self.temperature:
            self.search_config.temperature = self.temperature
        if self.search_config.top_p != self.top_p:
            self.search_config.top_p = self.top_p
        if self.search_config.max_tokens != self.max_tokens:
            self.search_config.max_tokens = self.max_tokens
        if self.search_config.system_prompt != self.system_prompt:
            self.search_config.system_prompt = self.system_prompt
        if self.search_config.custom_chat_template != self.custom_chat_template:
            self.search_config.custom_chat_template = self.custom_chat_template
        if isinstance(self.siftkv, dict):
            self.siftkv = SiftKVConfig(**self.siftkv)
        verifier_modes = sum((
            self.apc_ledger,
            self.native_step_ledger,
            self.siftkv.enabled,
        ))
        if verifier_modes > 1:
            raise ValueError("verifier optimization modes are mutually exclusive")
            
    def create_search_config(self, **kwargs) -> SearchConfig:
        """Create a search configuration with optional overrides."""
        return self.search_config.copy(**kwargs)

    def get_search_config(self, search_config: Optional[SearchConfig] = None) -> SearchConfig:
        """Get search configuration, using default if none provided."""
        if search_config is None:
            return self.search_config
        return search_config
