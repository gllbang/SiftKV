from vllm import LLM, SamplingParams
from collections.abc import Sequence
from typing import (TYPE_CHECKING, Any, Callable, ClassVar, Optional, Union,
                    cast, overload)
import gc
import hashlib
import torch
from collections import deque

import cloudpickle
from tqdm.auto import tqdm

from vllm.config import (CompilationConfig, ModelDType, TokenizerMode,
                         is_init_field)
from vllm.engine.arg_utils import (EngineArgs, HfOverrides, PoolerConfig,
                                   TaskOption)
from vllm.engine.llm_engine import LLMEngine
from vllm.entrypoints.chat_utils import (ChatCompletionMessageParam,
                                         ChatTemplateContentFormatOption,
                                         apply_hf_chat_template,
                                         apply_mistral_chat_template,
                                         parse_chat_messages,
                                         resolve_chat_template_content_format)
from vllm.entrypoints.score_utils import (_cosine_similarity,
                                          _validate_score_input_lens)
from vllm.entrypoints.utils import _validate_truncation_size
from vllm.inputs import PromptType, SingletonPrompt, TextPrompt, TokensPrompt
from vllm.inputs.parse import parse_and_batch_prompt
from vllm.logger import init_logger
from vllm.lora.request import LoRARequest
from vllm.model_executor.guided_decoding.guided_fields import (
    GuidedDecodingRequest, LLMGuidedOptions)
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.utils import set_random_seed
from vllm.outputs import (ClassificationRequestOutput, EmbeddingRequestOutput,
                          PoolingRequestOutput, RequestOutput,
                          ScoringRequestOutput)
from vllm.pooling_params import PoolingParams
from vllm.prompt_adapter.request import PromptAdapterRequest
from vllm.sampling_params import (GuidedDecodingParams, RequestOutputKind, SamplingParams)
from vllm.transformers_utils.tokenizer import (AnyTokenizer, MistralTokenizer, get_cached_tokenizer)
from vllm.usage.usage_lib import UsageContext
from vllm.utils import Counter, Device, deprecate_kwargs, is_list_of

from .generator_engine import GeneratorLLMEngine
from .generator_engine_compat import GeneratorLLMEngineV1
from .verifier_engine import VerifierLLMEngine

from .reward_utils import prepare_input, sigmoid
from .apc_scoring import score_marker_prefixes
from .math_shepherd_vllm import (
    MATH_SHEPHERD_ARCHITECTURE,
    register_math_shepherd_model,
)

import torch.cuda.nvtx as nvtx

logger = init_logger(__name__)

APC_LEDGER_REQUEST_BATCH_SIZE = 32
APC_LEDGER_REQUEST_TOKEN_BUDGET = 16384


def _batch_native_step_records(records):
    batch = []
    token_count = 0
    for record in records:
        prompt_len = len(record[0])
        if batch and (
            len(batch) >= APC_LEDGER_REQUEST_BATCH_SIZE
            or token_count + prompt_len > APC_LEDGER_REQUEST_TOKEN_BUDGET
        ):
            yield batch
            batch = []
            token_count = 0
        batch.append(record)
        token_count += prompt_len
    if batch:
        yield batch

# Custom synchronous LLM wrapper
class TTSLLM(LLM):
    def __init__(
        self,
        model: str,
        *,
        task: TaskOption = "auto",
        tokenizer: Optional[str] = None,
        tokenizer_mode: TokenizerMode = "auto",
        skip_tokenizer_init: bool = False,
        trust_remote_code: bool = False,
        allowed_local_media_path: str = "",
        tensor_parallel_size: int = 1,
        dtype: ModelDType = "auto",
        quantization: Optional[QuantizationMethods] = None,
        revision: Optional[str] = None,
        tokenizer_revision: Optional[str] = None,
        seed: Optional[int] = None,
        gpu_memory_utilization: float = 0.9,
        swap_space: float = 4,
        cpu_offload_gb: float = 0,
        enforce_eager: bool = False,
        max_seq_len_to_capture: int = 8192,
        disable_custom_all_reduce: bool = False,
        disable_async_output_proc: bool = False,
        hf_token: Optional[Union[bool, str]] = None,
        hf_overrides: Optional[HfOverrides] = None,
        mm_processor_kwargs: Optional[dict[str, Any]] = None,
        override_pooler_config: Optional[PoolerConfig] = None,
        compilation_config: Optional[Union[int, dict[str, Any]]] = None,
        # New parameters
        spec_beam_extension: bool = False,
        prefix_aware_scheduling: bool = False,
        apc_ledger: bool = False,
        native_step_ledger: bool = False,
        **kwargs,
    ) -> None:
        """LLM constructor."""

        if "disable_log_stats" not in kwargs:
            kwargs["disable_log_stats"] = True

        if "worker_cls" in kwargs:
            worker_cls = kwargs["worker_cls"]
            # if the worker_cls is not qualified string name,
            # we serialize it using cloudpickle to avoid pickling issues
            if isinstance(worker_cls, type):
                kwargs["worker_cls"] = cloudpickle.dumps(worker_cls)

        if hf_overrides is None:
            hf_overrides = {}

        if (
            task == "classify"
            and MATH_SHEPHERD_ARCHITECTURE
            in hf_overrides.get("architectures", [])
        ):
            register_math_shepherd_model()

        if compilation_config is not None:
            if isinstance(compilation_config, int):
                compilation_config_instance = CompilationConfig(
                    level=compilation_config)
            elif isinstance(compilation_config, dict):
                predicate = lambda x: is_init_field(CompilationConfig, x[0])
                compilation_config_instance = CompilationConfig(
                    **dict(filter(predicate, compilation_config.items())))
            else:
                compilation_config_instance = compilation_config
        else:
            compilation_config_instance = CompilationConfig()

        engine_args = EngineArgs(
            model=model,
            task=task,
            tokenizer=tokenizer,
            tokenizer_mode=tokenizer_mode,
            skip_tokenizer_init=skip_tokenizer_init,
            trust_remote_code=trust_remote_code,
            allowed_local_media_path=allowed_local_media_path,
            tensor_parallel_size=tensor_parallel_size,
            dtype=dtype,
            quantization=quantization,
            revision=revision,
            tokenizer_revision=tokenizer_revision,
            seed=seed,
            gpu_memory_utilization=gpu_memory_utilization,
            swap_space=swap_space,
            cpu_offload_gb=cpu_offload_gb,
            enforce_eager=enforce_eager,
            max_seq_len_to_capture=max_seq_len_to_capture,
            disable_custom_all_reduce=disable_custom_all_reduce,
            disable_async_output_proc=disable_async_output_proc,
            hf_token=hf_token,
            hf_overrides=hf_overrides,
            mm_processor_kwargs=mm_processor_kwargs,
            override_pooler_config=override_pooler_config,
            compilation_config=compilation_config_instance,
            **kwargs,
        )

        # Create the Engine (autoselects V0 vs V1)
        if task == 'generate' or task == 'auto': 
            # Check if we should use V1 engine
            import vllm.envs as envs
            if envs.VLLM_USE_V1 and GeneratorLLMEngineV1 is not None:
                engine_cls = GeneratorLLMEngineV1
                logger.info(f"Using V1 engine with speculative beam extension: {spec_beam_extension}")
            else:
                engine_cls = GeneratorLLMEngine
                logger.info(f"Using V0 engine with speculative beam extension: {spec_beam_extension}")
        else:
            engine_cls = VerifierLLMEngine
        logger.info(f"Prefix-aware scheduling enabled: {prefix_aware_scheduling}")
        self.llm_engine = engine_cls.from_engine_args(
            engine_args=engine_args, usage_context=UsageContext.LLM_CLASS)
        if apc_ledger and not self.llm_engine.cache_config.enable_prefix_caching:
            raise RuntimeError(
                "PRM prefix caching was requested but disabled by vLLM; "
                "marker scoring requires LAST pooling and a compatible model"
            )
        if apc_ledger:
            logger.info("PRM marker LAST scoring initialized with prefix caching enabled")
        if spec_beam_extension and isinstance(self.llm_engine, (GeneratorLLMEngine, GeneratorLLMEngineV1)):
            self.llm_engine.enable_spec_beam_extension()
        # if prefix_aware_scheduling:
        #     [scheduler.enable_prefix_aware_scheduling() for scheduler in self.llm_engine.scheduler]
        self.engine_class = type(self.llm_engine)
        # vLLM sleep mode owns the cache allocations through its CUDA memory
        # pool.  Keep this flag so task resets do not redundantly tear down
        # and recreate that pool after a sleep/wake cycle.
        self.enable_sleep_mode = bool(kwargs.get("enable_sleep_mode", False))

        self.request_counter = Counter()
        self.default_sampling_params: Union[dict[str, Any], None] = None
        self.model_path = model  # Store the model path for score_outputs dispatch
        self.apc_ledger = apc_ledger
        self.native_step_ledger = native_step_ledger
        self._apc_score_ledger: dict[tuple[int, ...], float] = {}
        self._apc_runtime_stats = {
            "apc_markers_requested": 0,
            "apc_ledger_hits": 0,
            "apc_unique_marker_requests": 0,
            "apc_request_token_work": 0,
        }
        self._native_step_score_ledger: dict[tuple[int, ...], float] = {}
        self._native_step_runtime_stats = {
            "native_step_markers_requested": 0,
            "native_step_ledger_hits": 0,
            "native_step_candidate_requests": 0,
            "native_step_request_token_work": 0,
            "native_step_marker_recomputes": 0,
        }

    def reset_task_state(self, seed: int | None = None) -> bool:
        """Clear request-local state before reusing a loaded model."""
        if self.llm_engine.has_unfinished_requests():
            raise RuntimeError("cannot reset task state with unfinished requests")
        for scheduler in self.llm_engine.scheduler:
            if scheduler.waiting or scheduler.running or scheduler.swapped:
                raise RuntimeError("cannot reset non-empty scheduler state")

        torch.cuda.synchronize()
        engine = self.llm_engine

        sequence_counter = Counter()
        engine.seq_counter = sequence_counter
        output_processor = getattr(engine, "output_processor", None)
        if hasattr(output_processor, "seq_counter"):
            output_processor.seq_counter = sequence_counter

        executor = engine.model_executor
        driver_worker = getattr(executor, "driver_worker", None)
        worker = getattr(driver_worker, "worker", driver_worker)

        # Recreate KV tensors and worker execution buffers without reloading the
        # model. This is substantially cheaper than constructing both LLMs, but
        # restores the physical cache state that a logical prefix reset leaves
        # behind.
        if (
            not self.enable_sleep_mode
            and
            hasattr(engine, "cache_config")
            and all(hasattr(engine.cache_config, name) for name in (
                "num_gpu_blocks", "num_cpu_blocks"
            ))
            and isinstance(engine.cache_config.num_gpu_blocks, int)
            and engine.cache_config.num_gpu_blocks > 0
            and isinstance(engine.cache_config.num_cpu_blocks, int)
            and hasattr(worker, "initialize_cache")
        ):
            if hasattr(worker, "cache_engine"):
                worker.cache_engine = []
            if hasattr(worker, "gpu_cache"):
                worker.gpu_cache = []
            gc.collect()
            torch.cuda.empty_cache()
            worker.initialize_cache(
                engine.cache_config.num_gpu_blocks,
                engine.cache_config.num_cpu_blocks,
            )
            torch.cuda.synchronize()

        # Recreate all host-side scheduling state while retaining model weights.
        # A prefix-cache reset alone does not restore PyObjectCache,
        # block-manager, or SchedulerContext state.
        can_rebuild_scheduler = all(hasattr(engine, name) for name in (
            "scheduler_config", "cache_config", "lora_config",
            "parallel_config", "scheduler_contexts",
            "cached_scheduler_outputs",
        ))
        if can_rebuild_scheduler and engine.scheduler:
            if getattr(engine.model_config, "use_async_output_proc", False):
                raise RuntimeError(
                    "task reset does not support async output processing"
                )
            pipeline_size = engine.parallel_config.pipeline_parallel_size
            scheduler_type = type(engine.scheduler[0])
            engine.scheduler = [
                scheduler_type(
                    engine.scheduler_config,
                    engine.cache_config,
                    engine.lora_config,
                    pipeline_size,
                    None,
                )
                for _ in range(pipeline_size)
            ]
            context_type = type(engine.scheduler_contexts[0])
            engine.scheduler_contexts = [
                context_type(
                    multi_step_stream_outputs=(
                        engine.scheduler_config.multi_step_stream_outputs
                    )
                )
                for _ in range(pipeline_size)
            ]
            cached_output_type = type(engine.cached_scheduler_outputs[0])
            engine.cached_scheduler_outputs = [
                cached_output_type() for _ in range(pipeline_size)
            ]
            if hasattr(output_processor, "scheduler"):
                output_processor.scheduler = engine.scheduler
            if hasattr(engine, "seq_id_to_seq_group"):
                engine.seq_id_to_seq_group.clear()
            if hasattr(engine, "_skip_scheduling_next_step"):
                engine._skip_scheduling_next_step = False

        model_runner = getattr(driver_worker, "model_runner", None)
        generators = getattr(model_runner, "generators", None)
        if isinstance(generators, dict):
            generators.clear()
        inter_data_cache = getattr(model_runner, "inter_data_cache", None)
        if isinstance(inter_data_cache, dict):
            inter_data_cache.clear()
        sampling_cache = getattr(model_runner, "sampling_metadata_cache", None)
        if sampling_cache is not None:
            model_runner.sampling_metadata_cache = type(sampling_cache)()
        for scheduler in engine.scheduler:
            finished_ids = getattr(scheduler, "_finished_requests_ids", None)
            if hasattr(finished_ids, "clear"):
                finished_ids.clear()

        if seed is not None:
            set_random_seed(seed)
            self.request_counter = Counter()
        self._apc_score_ledger.clear()
        self._native_step_score_ledger.clear()
        self._apc_runtime_stats = {
            "apc_markers_requested": 0,
            "apc_ledger_hits": 0,
            "apc_unique_marker_requests": 0,
            "apc_request_token_work": 0,
        }
        self._native_step_runtime_stats = {
            "native_step_markers_requested": 0,
            "native_step_ledger_hits": 0,
            "native_step_candidate_requests": 0,
            "native_step_request_token_work": 0,
            "native_step_marker_recomputes": 0,
        }
        if self.reset_prefix_cache() is False:
            return False
        return True

    @staticmethod
    def _rng_hash(state: torch.Tensor) -> str:
        return hashlib.sha256(state.cpu().numpy().tobytes()).hexdigest()

    def task_state_snapshot(self) -> dict[str, Any]:
        """Return a read-only fingerprint of state that can cross requests."""
        engine = self.llm_engine
        executor = engine.model_executor
        driver_worker = getattr(executor, "driver_worker", None)
        worker = getattr(driver_worker, "worker", driver_worker)
        model_runner = getattr(worker, "model_runner", None)
        generators = getattr(model_runner, "generators", {})
        generator_states = {
            str(request_id): self._rng_hash(generator.get_state())
            for request_id, generator in generators.items()
        } if isinstance(generators, dict) else {}

        sampling_cache = getattr(model_runner, "sampling_metadata_cache", None)
        sampling_objects = getattr(
            sampling_cache, "_seq_group_to_sample_cache", {}
        )
        sampling_cache_state = {
            str(num_seqs): {
                "index": getattr(cache, "_index", None),
                "capacity": len(getattr(cache, "_obj_cache", ())),
            }
            for num_seqs, cache in sampling_objects.items()
        } if isinstance(sampling_objects, dict) else {}

        scheduler_state = []
        for scheduler in engine.scheduler:
            block_manager = getattr(scheduler, "block_manager", None)
            block_allocator = getattr(block_manager, "block_allocator", None)
            allocators = getattr(block_allocator, "_allocators", {})
            allocator_state = {}
            if isinstance(allocators, dict):
                for device, allocator in allocators.items():
                    base = getattr(allocator, "_hashless_allocator", allocator)
                    free_blocks = list(
                        getattr(base, "_free_block_indices", ())
                    )
                    block_pool = getattr(allocator, "_block_pool", None)
                    pool_free_ids = list(
                        getattr(block_pool, "_free_ids", ())
                    )
                    allocator_state[str(device)] = {
                        "free_count": len(free_blocks),
                        "free_order_hash": hashlib.sha256(
                            repr(free_blocks).encode("ascii")
                        ).hexdigest(),
                        "free_head": free_blocks[:8],
                        "free_tail": free_blocks[-8:],
                        "pool_free_order_hash": hashlib.sha256(
                            repr(pool_free_ids).encode("ascii")
                        ).hexdigest(),
                        "cached_blocks": len(
                            getattr(allocator, "_cached_blocks", {})
                        ),
                        "touched_blocks": len(
                            getattr(allocator, "_touched_blocks", ())
                        ),
                        "evictor_blocks": getattr(
                            getattr(allocator, "evictor", None),
                            "num_blocks", None
                        ),
                    }
            computed_tracker = getattr(
                block_manager, "_computed_blocks_tracker", None
            )
            last_access_tracker = getattr(
                block_manager, "_last_access_blocks_tracker", None
            )
            scheduler_state.append({
                "waiting": len(scheduler.waiting),
                "running": len(scheduler.running),
                "swapped": len(scheduler.swapped),
                "finished_request_ids": list(
                    getattr(scheduler, "_finished_requests_ids", ())
                ),
                "block_tables": len(
                    getattr(block_manager, "block_tables", {})
                ),
                "computed_tracker_hashes": len(getattr(
                    computed_tracker, "_seq_id_to_blocks_hashes", {}
                )),
                "computed_tracker_tokens": len(getattr(
                    computed_tracker, "_seq_id_to_num_tokens_computed", {}
                )),
                "last_access_tracker": len(getattr(
                    last_access_tracker, "_seq_last_access", {}
                )),
                "allocators": allocator_state,
            })

        contexts = [{
            "output_queue": len(context.output_queue),
            "request_outputs": len(context.request_outputs),
            "has_metadata": context.seq_group_metadata_list is not None,
            "has_scheduler_outputs": context.scheduler_outputs is not None,
        } for context in getattr(engine, "scheduler_contexts", ())]
        cached_outputs = [{
            "has_metadata": cached.seq_group_metadata_list is not None,
            "has_scheduler_outputs": cached.scheduler_outputs is not None,
            "has_last_output": cached.last_output is not None,
        } for cached in getattr(engine, "cached_scheduler_outputs", ())]
        worker_metadata = getattr(worker, "_seq_group_metadata_cache", {})

        return {
            "request_counter": getattr(self.request_counter, "counter", None),
            "sequence_counter": getattr(engine.seq_counter, "counter", None),
            "seq_id_to_seq_group": sorted(
                str(key) for key in getattr(engine, "seq_id_to_seq_group", {})
            ),
            "scheduler": scheduler_state,
            "scheduler_contexts": contexts,
            "cached_scheduler_outputs": cached_outputs,
            "worker_metadata_request_ids": sorted(
                str(key) for key in worker_metadata
            ),
            "generator_states": generator_states,
            "sampling_metadata_cache": sampling_cache_state,
            "cpu_rng": self._rng_hash(torch.random.get_rng_state()),
            "cuda_rng": (
                self._rng_hash(torch.cuda.get_rng_state())
                if torch.cuda.is_available() else None
            ),
        }

    def generate_text(self, prompts, **kwargs):
        assert isinstance(self.llm_engine, (GeneratorLLMEngine, GeneratorLLMEngineV1)), "GeneratorLLMEngine or GeneratorLLMEngineV1 is required for generate_text"
        request_outputs = self.generate(prompts, **kwargs)
        return request_outputs

    def _validate_and_add_requests(
        self,
        prompts: Union[PromptType, Sequence[PromptType]],
        params: Union[SamplingParams, Sequence[SamplingParams], PoolingParams,
                      Sequence[PoolingParams]],
        *,
        use_tqdm: Union[bool, Callable[..., tqdm]] = True,
        lora_request: Optional[Union[Sequence[LoRARequest], LoRARequest]],
        prompt_adapter_request: Optional[PromptAdapterRequest],
        tokenization_kwargs: Optional[dict[str, Any]] = None,
        guided_options: Optional[GuidedDecodingRequest] = None,
        priority: Optional[list[int]] = None,
    ) -> None:
        if priority is not None:
            # For V1 engine, priority handling might be different
            if hasattr(self.llm_engine, 'scheduler'):
                for scheduler in self.llm_engine.scheduler:
                    scheduler.scheduler_config.policy = "priority"
        super()._validate_and_add_requests(
            prompts=prompts,
            params=params,
            use_tqdm=use_tqdm,
            lora_request=lora_request,
            prompt_adapter_request=prompt_adapter_request,
            guided_options=guided_options,
            tokenization_kwargs=tokenization_kwargs,
            priority=priority)
        if priority is not None and hasattr(self.llm_engine, 'scheduler'):
            for scheduler in self.llm_engine.scheduler:
                # sort the requests by priority
                requests = scheduler.waiting
                scheduler.waiting = deque(sorted(requests, key=lambda x: x.priority))
    
    def encode(
        self,
        prompts: Union[Union[PromptType, Sequence[PromptType]],
                       Optional[Union[str, list[str]]]] = None,
        pooling_params: Optional[Union[PoolingParams,
                                       Sequence[PoolingParams]]] = None,
        prompt_token_ids: Optional[Union[list[int], list[list[int]]]] = None,
        truncate_prompt_tokens: Optional[int] = None,
        use_tqdm: Union[bool, Callable[..., tqdm]] = True,
        lora_request: Optional[Union[list[LoRARequest], LoRARequest]] = None,
        prompt_adapter_request: Optional[PromptAdapterRequest] = None,
        priority: Optional[list[int]] = None,
    ) -> list[PoolingRequestOutput]:
        runner_type = self.llm_engine.model_config.runner_type
        if runner_type != "pooling":
            messages = ["LLM.encode() is only supported for pooling models."]

            supported_runner_types = self.llm_engine.model_config \
                .supported_runner_types
            if "pooling" in supported_runner_types:
                messages.append(
                    "Your model supports the 'pooling' runner, but is "
                    f"currently initialized for the '{runner_type}' runner. "
                    "Please initialize vLLM using `--task embed`, "
                    "`--task classify`, `--task score` etc.")

            raise ValueError(" ".join(messages))

        if prompt_token_ids is not None:
            parsed_prompts = self._convert_v1_inputs(
                prompts=cast(Optional[Union[str, list[str]]], prompts),
                prompt_token_ids=prompt_token_ids,
            )
        else:
            parsed_prompts = cast(Union[PromptType, Sequence[PromptType]],
                                  prompts)

        if pooling_params is None:
            # Use default pooling params.
            pooling_params = PoolingParams()
        elif isinstance(pooling_params, PoolingParams):
            pooling_params.verify(self.llm_engine.model_config)
        else:
            for pooling_param in pooling_params:
                pooling_param.verify(self.llm_engine.model_config)

        tokenization_kwargs: dict[str, Any] = {}
        _validate_truncation_size(self.llm_engine.model_config.max_model_len,
                                  truncate_prompt_tokens, tokenization_kwargs)

        self._validate_and_add_requests(
            prompts=parsed_prompts,
            params=pooling_params,
            use_tqdm=use_tqdm,
            lora_request=lora_request,
            tokenization_kwargs=tokenization_kwargs,
            prompt_adapter_request=prompt_adapter_request,
            priority=priority,
        )

        outputs = self._run_engine(use_tqdm=use_tqdm)
        return self.engine_class.validate_outputs(outputs,
                                                  PoolingRequestOutput)


    def score_outputs(self, questions, outputs, system_prompt, **kwargs):
        """Dispatch to the correct scoring implementation based on model_path."""
        # assert isinstance(self.llm_engine, VerifierLLMEngine), "VerifierLLMEngine is required for score_outputs"
        if self.apc_ledger:
            return self._score_outputs_apc_ledger(
                questions, outputs, system_prompt, **kwargs
            )
        if self.native_step_ledger:
            return self._score_outputs_native_step_ledger(
                questions, outputs, system_prompt, **kwargs
            )
        model_name = self.model_path.rstrip("/")
        if model_name.endswith("math-shepherd-mistral-7b-prm"):
            return self._score_outputs_math_shepherd(questions, outputs, system_prompt, **kwargs)
        elif model_name.endswith((
            "Skywork-o1-Open-PRM-Qwen-2.5-1.5B",
            "Skywork-o1-Open-PRM-Qwen-2.5-7B",
        )):
            return self._score_outputs_skywork(questions, outputs, system_prompt, **kwargs)
        else:
            raise NotImplementedError(f"score_outputs not implemented for model_path: {self.model_path}")

    def score_outputs_exact(self, questions, outputs, system_prompt, **kwargs):
        """Recompute reference scores without consulting prior score ledgers."""
        # Reference cutoff scoring starts from a fresh KV cache and does not
        # reuse marker scores from the preceding scoring request.
        self.reset_prefix_cache()
        if self.apc_ledger:
            return self._score_outputs_apc_ledger(
                questions, outputs, system_prompt,
                use_score_ledger=False, **kwargs
            )
        model_name = self.model_path.rstrip("/")
        if model_name.endswith("math-shepherd-mistral-7b-prm"):
            return self._score_outputs_math_shepherd(
                questions, outputs, system_prompt, **kwargs
            )
        if model_name.endswith((
            "Skywork-o1-Open-PRM-Qwen-2.5-1.5B",
            "Skywork-o1-Open-PRM-Qwen-2.5-7B",
        )):
            return self._score_outputs_skywork(
                questions, outputs, system_prompt, **kwargs
            )
        raise NotImplementedError(
            f"score_outputs_exact not implemented for model_path: {self.model_path}"
        )

    def score_token_ids(self, token_batches, marker_offsets, **kwargs):
        """Score prepared verifier tokens without formatting and tokenizing again."""
        if len(token_batches) != len(marker_offsets):
            raise ValueError("token batches and marker offsets must have equal length")
        requests = [
            TokensPrompt(prompt_token_ids=list(token_ids))
            for token_ids in token_batches
        ]
        request_outputs = self.encode(requests, **kwargs)
        model_name = self.model_path.rstrip("/")
        scores = []
        for offsets, request_output in zip(
            marker_offsets, request_outputs, strict=True
        ):
            data = request_output.outputs.data
            if model_name.endswith("math-shepherd-mistral-7b-prm"):
                values = data[:, 0].tolist()
                if len(values) != len(offsets):
                    raise RuntimeError(
                        "Math-Shepherd STEP pooling returned a different marker count"
                    )
                scores.append(values)
            elif model_name.endswith((
                "Skywork-o1-Open-PRM-Qwen-2.5-1.5B",
                "Skywork-o1-Open-PRM-Qwen-2.5-7B",
            )):
                flat = data[:, 0]
                scores.append([
                    sigmoid(float(flat[offset])) for offset in offsets
                ])
            else:
                raise NotImplementedError(
                    f"score_token_ids not implemented for model_path: {self.model_path}"
                )
        return scores

    def _score_outputs_apc_ledger(
        self, questions, outputs, system_prompt, *, use_score_ledger=True, **kwargs
    ):
        """Score marker-ending prefixes with LAST pooling and native APC."""
        model_name = self.model_path.rstrip("/")
        is_math_shepherd = model_name.endswith("math-shepherd-mistral-7b-prm")
        is_skywork = model_name.endswith((
            "Skywork-o1-Open-PRM-Qwen-2.5-1.5B",
            "Skywork-o1-Open-PRM-Qwen-2.5-7B",
        ))
        if not (is_math_shepherd or is_skywork):
            raise NotImplementedError(
                f"APC scoring is not implemented for model_path: {self.model_path}"
            )
        tokenizer = self.get_tokenizer()
        trajectories = []
        for question, candidates in zip(questions, outputs, strict=True):
            candidate_prefixes = []
            for candidate in candidates:
                if is_math_shepherd:
                    prompt = system_prompt + "\n" + question + "\n"
                    marked = candidate.replace("\n\n", " ки\n\n")
                    if not marked.endswith("\n\n"):
                        marked += " ки"
                    token_ids = tokenizer.encode(
                        f"{prompt} {marked}", truncation=True, max_length=4096
                    )
                    offsets = [
                        i for i, token_id in enumerate(token_ids)
                        if token_id == 12902
                    ]
                else:
                    token_ids, _, reward_flags = prepare_input(
                        question, candidate, tokenizer=tokenizer,
                        step_token="\n\n",
                    )
                    offsets = [i for i, flag in enumerate(reward_flags) if flag]
                candidate_prefixes.append([
                    tuple(token_ids[:offset + 1]) for offset in offsets
                ])
            trajectories.append(candidate_prefixes)

        def encode_prefixes(prefixes):
            request_outputs = self.encode([
                TokensPrompt(prompt_token_ids=list(prefix)) for prefix in prefixes
            ], **kwargs)
            values = []
            for request_output in request_outputs:
                data = request_output.outputs.data
                if data.ndim != 1 or len(data) != (2 if is_math_shepherd else 1):
                    raise RuntimeError("PRM marker scoring requires LAST output")
                value = float(data[0])
                values.append(value if is_math_shepherd else sigmoid(value))
            return values

        ledger = self._apc_score_ledger if use_score_ledger else {}
        scores, stats = score_marker_prefixes(
            trajectories, ledger, encode_prefixes,
            batch_size=APC_LEDGER_REQUEST_BATCH_SIZE,
            token_budget=APC_LEDGER_REQUEST_TOKEN_BUDGET,
        )
        for name, value in stats.items():
            self._apc_runtime_stats[name] += value
        return scores

    def _score_outputs_native_step_ledger(
        self, questions, outputs, system_prompt, **kwargs
    ):
        """Pool cache-miss markers and restore full trajectories from a ledger."""
        tokenizer = self.get_tokenizer()
        candidate_records = []
        nested_prefixes = []
        missing_marker_count = 0
        for question, candidates in zip(questions, outputs):
            question_prefixes = []
            for candidate in candidates:
                prompt = system_prompt + "\n" + question + "\n"
                marked = candidate.replace("\n\n", " ки\n\n")
                if not marked.endswith("\n\n"):
                    marked += " ки"
                token_ids = tokenizer.encode(
                    f"{prompt} {marked}",
                    truncation=True,
                    max_length=4096,
                )
                offsets = [
                    index for index, token_id in enumerate(token_ids)
                    if token_id == 12902
                ]
                prefixes = [
                    tuple(token_ids[:offset + 1]) for offset in offsets
                ]
                question_prefixes.append(prefixes)
                candidate_missing = sum(
                    prefix not in self._native_step_score_ledger
                    for prefix in prefixes
                )
                if candidate_missing:
                    candidate_records.append((token_ids, prefixes))
                    missing_marker_count += candidate_missing
            nested_prefixes.append(question_prefixes)

        for record_batch in _batch_native_step_records(candidate_records):
            requests = [
                TokensPrompt(prompt_token_ids=token_ids)
                for token_ids, _ in record_batch
            ]
            request_outputs = self.encode(requests, **kwargs)
            for (_, prefixes), request_output in zip(
                record_batch, request_outputs, strict=True
            ):
                scores = request_output.outputs.data[:, 0].tolist()
                if len(scores) > len(prefixes):
                    raise RuntimeError(
                        "native STEP pooler returned more scores than markers"
                    )
                scored_prefixes = prefixes[-len(scores):] if scores else []
                for prefix, score in zip(scored_prefixes, scores, strict=True):
                    self._native_step_score_ledger[prefix] = float(score)
                missing = [
                    prefix for prefix in prefixes
                    if prefix not in self._native_step_score_ledger
                ]
                if missing:
                    raise RuntimeError(
                        f"native STEP ledger is missing {len(missing)} cached "
                        "marker scores"
                    )
                self._native_step_runtime_stats[
                    "native_step_marker_recomputes"
                ] += len(scores)

        marker_count = sum(
            len(prefixes)
            for candidates in nested_prefixes
            for prefixes in candidates
        )
        missing_candidates = len(candidate_records)
        stats = self._native_step_runtime_stats
        stats["native_step_markers_requested"] += marker_count
        stats["native_step_ledger_hits"] += marker_count - missing_marker_count
        stats["native_step_candidate_requests"] += missing_candidates
        stats["native_step_request_token_work"] += sum(
            len(token_ids) for token_ids, _ in candidate_records
        )
        return [
            [[self._native_step_score_ledger[prefix] for prefix in prefixes]
             for prefixes in candidates]
            for candidates in nested_prefixes
        ]

    def verifier_runtime_stats(self):
        if self.apc_ledger:
            return dict(self._apc_runtime_stats)
        if self.native_step_ledger:
            return dict(self._native_step_runtime_stats)
        return {}

    def _score_outputs_math_shepherd(self, questions, outputs, system_prompt, **kwargs):
        inputs_for_prm = []
        lengths = []
        tokenizer = self.get_tokenizer()
        for question, output in zip(questions, outputs):
            prompt = system_prompt + "\n" + question + "\n"
            special_outputs = [o.replace("\n\n", " ки\n\n") for o in output]
            special_outputs = [
                o + " ки" if o[-2:] != "\n\n" else o for o in special_outputs
            ]
            special_outputs = [f"{prompt} {o}" for o in special_outputs]
            special_outputs = [TokensPrompt(prompt_token_ids=tokenizer.encode(o, truncation=True, max_length=4096)) for o in special_outputs]
            inputs_for_prm.extend(special_outputs)
            lengths.append(len(output))
        nvtx.range_push("encode")
        request_outputs = self.encode(inputs_for_prm, **kwargs)
        nvtx.range_pop()
        flat_scores = []
        for output in request_outputs:
            data = output.outputs.data
            if data.ndim == 1:
                flat_scores.append([float(data[0])])
            else:
                flat_scores.append(data[:, 0].tolist())
        output_scores = []
        offset = 0
        for length in lengths:
            output_scores.append(flat_scores[offset:offset + length])
            offset += length
        return output_scores

    def _score_outputs_skywork(self, questions, outputs, _, **kwargs):
        all_scores = []
        tokenizer = self.get_tokenizer()
        flat_input_ids = []
        flat_reward_flags = []
        boundaries = []  # (num_outputs for each question)
        for question, output in zip(questions, outputs):
            processed_data = [prepare_input(question, o, tokenizer=tokenizer, step_token="\n\n") for o in output]
            input_ids, steps, reward_flags = zip(*processed_data)
            flat_input_ids.extend(input_ids)
            flat_reward_flags.extend(reward_flags)
            boundaries.append(len(output))
        prompts = [TokensPrompt(prompt_token_ids=input_id) for input_id in flat_input_ids]
        rewards = self.encode(prompts)
        # Now reconstruct the nested structure
        idx = 0
        for num_outputs in boundaries:
            step_rewards = []
            for _ in range(num_outputs):
                reward = rewards[idx]
                reward_flag = flat_reward_flags[idx]
                reward_embedding = reward.outputs.data.tolist()
                step_reward = []
                for i, flag in enumerate(reward_flag):
                    if flag == 1:
                        step_reward.append(sigmoid(reward_embedding[i][0]))
                step_rewards.append(step_reward)
                idx += 1
            all_scores.append(step_rewards)
        return all_scores
