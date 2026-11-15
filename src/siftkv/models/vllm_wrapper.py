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
# Force V0 since reward models are not supported in V1
os.environ["VLLM_USE_V1"] = "0"
import logging
import multiprocessing as mp
import pickle
import traceback
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
import time
import torch
from vllm import SamplingParams

from siftkv.protocol import CandidateSpec, ReducerSpec, ScoreSelectResult

from siftkv.config import FastTTSConfig
from .tts_llm import TTSLLM
from .math_shepherd_vllm import (
    MATH_SHEPHERD_ARCHITECTURE,
    MATH_SHEPHERD_STEP_TAG_ID,
)

logger = logging.getLogger(__name__)


class BaseVLLMModelWrapper(ABC):
    """Base class for VLLM model wrappers."""
    
    def __init__(
        self,
        config: FastTTSConfig,
        enable_sleep_mode: bool = False,
    ):
        self.config = config
        self.enable_sleep_mode = enable_sleep_mode
            
        # Initialize model
        self.model = None
        self.process = None
        self._initialize_model()
        
    def _initialize_model(self):
        """Initialize the VLLM model."""
        if self.model_type == "generator":
            logger.info(f"Initializing {self.model_type} model: {self.config.generator_vllm_config['model']}")
        elif self.model_type == "verifier":
            logger.info(f"Initializing {self.model_type} model: {self.config.verifier_vllm_config['model']}")

        # If sleep mode is enabled, use a separate process
        # if self.enable_sleep_mode:
        self._initialize_model_in_process()
        # else:
            # self._initialize_model_direct()
        
    def _initialize_model_direct(self):
        """Initialize model directly in current process."""
        model_kwargs = self._get_model_kwargs()
        try:
            self.model = TTSLLM(**model_kwargs)
        except Exception as e:
            raise e
        logger.info(f"{self.model_type.capitalize()} model initialized successfully")
        
    def _initialize_model_in_process(self):
        """Initialize model in a separate process to avoid sleep mode conflicts."""
        # Create a pipe for communication
        self.parent_conn, child_conn = mp.Pipe()
        
        # Start the model process
        self.process = mp.Process(
            target=self._model_process_worker,
            args=(
                child_conn,
                self._get_model_kwargs(),
                self.model_type,
                self.config.siftkv,
                self.config.system_prompt,
            )
        )
        # Set start method to 'spawn' for better CUDA isolation
        if mp.get_start_method() != 'spawn':
            logger.warning("Setting start method to 'spawn'")
            mp.set_start_method('spawn', force=True)
        self.process.start()
        
        # Wait for initialization confirmation
        result = self.parent_conn.recv()
        if result.get('error') or result.get('status') != 'initialized':
            details = result.get('traceback') or result.get('error')
            raise RuntimeError(
                f"Failed to initialize {self.model_type} model: {details}"
            )
        
        logger.info(f"{self.model_type.capitalize()} model initialized successfully in separate process")
        
    def _model_process_worker(
        self, conn, model_kwargs, model_type, siftkv_config, system_prompt
    ):
        """Worker process for model initialization and inference."""
        try:
            pid = os.getpid()
            logger.info("Starting %s worker process PID %s", model_type, pid)
            
            # Reward models and the artifact's custom engines require V0.
            os.environ["VLLM_USE_V1"] = "0"

            # vLLM's CUDA memory-pool sleep path allocates a CPU backup for
            # every weight allocation.  On some CUDA/driver combinations the
            # pinned-host allocation fails with ``CUDA error: invalid
            # argument`` even though pageable host memory is available.  The
            # Capacity recovery only needs a correct host backup, so use
            # pageable memory for that path.  Normal runs never enter this
            # branch and retain vLLM's default pinned-memory behavior.
            enable_sleep_mode = model_kwargs.get('enable_sleep_mode', False)
            if enable_sleep_mode:
                try:
                    import vllm.device_allocator.cumem as _cumem
                    _cumem.is_pin_memory_available = lambda: False
                except Exception as exc:
                    logger.warning(
                        "Could not select pageable sleep backups: %s", exc
                    )

            # SiftKV reuses the verifier weights and fused layers loaded by vLLM.
            # This keeps the baseline and optimized path on one numerical backend.
            siftkv_runtime = None
            if model_type == "verifier" and siftkv_config.enabled:
                from siftkv.worker import SiftKVWorkerRuntime
                model = TTSLLM(**model_kwargs)
                tokenizer = model.get_tokenizer()
                siftkv_runtime = SiftKVWorkerRuntime(
                    model=model,
                    tokenizer=tokenizer,
                    model_path=model_kwargs["model"],
                    system_prompt=system_prompt,
                    config=siftkv_config,
                )
            else:
                model = TTSLLM(**model_kwargs)
                tokenizer = model.get_tokenizer()
            
            if enable_sleep_mode and model is not None:
                model.sleep()
            conn.send({'status': 'initialized'})
            
            # Keep the process alive and handle requests
            while True:
                try:
                    request = conn.recv()
                    if request.get('action') == 'shutdown':
                        break
                    elif request.get('action') == 'generate':
                        if enable_sleep_mode:
                            # Enhanced memory management for wake up
                            # torch.cuda.empty_cache()
                            # torch.cuda.synchronize()  # Ensure all operations complete
                            model.wake_up()
                        result = model.generate_text(
                            request['prompts'], 
                            **request.get('kwargs', {})
                        )
                        if enable_sleep_mode:
                            model.sleep()
                            # torch.cuda.empty_cache()
                            # torch.cuda.synchronize()
                        conn.send({'result': result})
                    elif request.get('action') == 'reset_prefix_cache':
                        result = model.reset_prefix_cache()
                        conn.send({'result': result})
                    elif request.get('action') == 'reset_task_state':
                        if enable_sleep_mode:
                            model.wake_up()
                        result = model.reset_task_state(request.get('seed'))
                        if enable_sleep_mode:
                            model.sleep()
                        conn.send({'result': result})
                    elif request.get('action') == 'task_state_snapshot':
                        conn.send({'result': model.task_state_snapshot()})
                    elif request.get('action') == 'score':
                        if enable_sleep_mode:
                            # Enhanced memory management for wake up
                            # torch.cuda.empty_cache()
                            # torch.cuda.synchronize()
                            model.wake_up()
                        result = model.score_outputs(
                            request['questions'], 
                            request['outputs'], 
                            request.get('system_prompt', ''),
                            **request.get('kwargs', {})
                        )
                        if enable_sleep_mode:
                            model.sleep()
                            # torch.cuda.empty_cache()
                            # torch.cuda.synchronize()
                        conn.send({'result': result})
                    elif request.get('action') == 'score_exact':
                        if enable_sleep_mode:
                            model.wake_up()
                        result = model.score_outputs_exact(
                            request['questions'],
                            request['outputs'],
                            request.get('system_prompt', ''),
                            **request.get('kwargs', {})
                        )
                        if enable_sleep_mode:
                            model.sleep()
                        conn.send({'result': result})
                    elif request.get('action') == 'siftkv_init_context':
                        if siftkv_runtime is None:
                            raise RuntimeError("SiftKV verifier runtime is disabled")
                        if enable_sleep_mode:
                            model.wake_up()
                        result = siftkv_runtime.init_context(
                            request['problem_id'], request['question']
                        )
                        if enable_sleep_mode:
                            model.sleep()
                        conn.send({'result': result})
                    elif request.get('action') == 'siftkv_score_select':
                        if siftkv_runtime is None:
                            raise RuntimeError("SiftKV verifier runtime is disabled")
                        if enable_sleep_mode:
                            model.wake_up()
                        result = siftkv_runtime.score_select(
                            request['candidates'],
                            request['reducer'],
                            request['aggregation'],
                        )
                        if enable_sleep_mode:
                            model.sleep()
                        conn.send({'result': result})
                    elif request.get('action') == 'lmcache_score_candidates':
                        if siftkv_runtime is None:
                            raise RuntimeError("LMCache verifier runtime is disabled")
                        if enable_sleep_mode:
                            model.wake_up()
                        result = siftkv_runtime.score_candidates(
                            request['candidates'], request['aggregation']
                        )
                        if enable_sleep_mode:
                            model.sleep()
                        conn.send({'result': result})
                    elif request.get('action') == 'lmcache_release_handles':
                        if siftkv_runtime is None:
                            raise RuntimeError("LMCache verifier runtime is disabled")
                        result = siftkv_runtime.release_handles(
                            request['handle_ids']
                        )
                        conn.send({'result': result})
                    elif request.get('action') == 'siftkv_release_search':
                        if siftkv_runtime is None:
                            raise RuntimeError("SiftKV verifier runtime is disabled")
                        siftkv_runtime.release_search(request['problem_id'])
                        conn.send({'result': None})
                    elif request.get('action') == 'get_tokenizer_info':
                        # Send basic tokenizer info
                        tokenizer_info = {
                            'name': getattr(tokenizer, 'name_or_path', 'unknown'),
                            'vocab_size': getattr(tokenizer, 'vocab_size', 0)
                        }
                        conn.send({'tokenizer_info': tokenizer_info})
                    elif request.get('action') == 'verifier_runtime_stats':
                        result = (
                            model.verifier_runtime_stats()
                            if model is not None else {}
                        )
                        conn.send({'result': result})
                    elif request.get('action') == 'apply_chat_template':
                        result = tokenizer.apply_chat_template(
                            request['conversations'],
                            add_generation_prompt=request.get('add_generation_prompt', True),
                            continue_final_message=request.get('continue_final_message', False),
                            tokenize=request.get('tokenize', False)
                        )
                        conn.send({'result': result})
                    elif request.get('action') == 'tokenize':
                        tokens = tokenizer.tokenize(request['text'])
                        conn.send({'tokens': tokens})
                    elif request.get('action') == 'encode':
                        token_ids = tokenizer.encode(request['text'])
                        conn.send({'token_ids': token_ids})
                    elif request.get('action') == 'decode':
                        text = tokenizer.decode(request['token_ids'])
                        conn.send({'text': text})
                except EOFError:
                    break
                except Exception as e:
                    # A malformed or capacity-limited request must not tear down
                    # the model process before the controller can release state.
                    conn.send({
                        'error': str(e),
                        'traceback': traceback.format_exc(),
                    })
                    
        except Exception as e:
            conn.send({
                'error': str(e),
                'traceback': traceback.format_exc(),
            })
        finally:
            # Clean up CUDA memory
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            conn.close()
        
    @property
    @abstractmethod
    def model_type(self) -> str:
        """Return the model type (generator or verifier)."""
        pass
        
    @abstractmethod
    def _get_model_kwargs(self) -> Dict[str, Any]:
        """Get model initialization arguments."""
        pass
        
    def get_tokenizer(self):
        """Get the tokenizer from the model."""
        if self.process:
            # For process-based models, we need to get tokenizer info through the process
            # Since we can't directly access the tokenizer, we'll create a simple wrapper
            # that can handle basic tokenization needs
            return ProcessTokenizerWrapper(self.parent_conn)
        return self.model.get_tokenizer()
        
    def get_tokenizer_info(self):
        """Get tokenizer information for process-based models."""
        if self.process:
            self.parent_conn.send({'action': 'get_tokenizer_info'})
            result = self.parent_conn.recv()
            return result.get('tokenizer_info')
        return None
        
    def wake_up(self):
        """Wake up the model if it's in sleep mode."""
        if self.process:
            # Send wake up command to process
            self.parent_conn.send({'action': 'wake_up'})
            _ = self.parent_conn.recv()
        elif self.model and hasattr(self.model, 'wake_up'):
            self.model.wake_up()
            
    def sleep(self):
        """Put the model to sleep to save memory."""
        if self.process:
            # Send sleep command to process
            self.parent_conn.send({'action': 'sleep'})
            _ = self.parent_conn.recv()
        elif self.model and hasattr(self.model, 'sleep'):
            self.model.sleep()
            
    def shutdown(self):
        """Shutdown the model gracefully."""
        if self.process:
            try:
                # Send shutdown command to process
                self.parent_conn.send({'action': 'shutdown'})
                self.process.join(timeout=10)  # Add timeout
            except (BrokenPipeError, EOFError):
                # Process may have already terminated
                pass
            finally:
                if self.process.is_alive():
                    self.process.terminate()
                    self.process.join(timeout=5)
                self.parent_conn.close()
                self.process = None
        elif self.model:
            del self.model
        logger.info(f"{self.model_type.capitalize()} model shutdown complete")

    def reset_prefix_cache(self) -> bool:
        if self.process:
            self.parent_conn.send({'action': 'reset_prefix_cache'})
            result = self.parent_conn.recv()
            if result.get('error'):
                raise RuntimeError(result['error'])
            return result.get('result') is not False
        if self.model is None:
            raise RuntimeError("model is not initialized")
        return self.model.reset_prefix_cache() is not False

    def reset_task_state(self, seed: int | None = None) -> bool:
        if self.process:
            self.parent_conn.send({'action': 'reset_task_state', 'seed': seed})
            result = self.parent_conn.recv()
            if result.get('error'):
                raise RuntimeError(result['error'])
            return result.get('result') is not False
        if self.model is None:
            raise RuntimeError("model is not initialized")
        return self.model.reset_task_state(seed) is not False

    def task_state_snapshot(self) -> dict[str, Any]:
        if self.process:
            self.parent_conn.send({'action': 'task_state_snapshot'})
            result = self.parent_conn.recv()
            if result.get('error'):
                raise RuntimeError(result['error'])
            return result['result']
        if self.model is None:
            raise RuntimeError("model is not initialized")
        return self.model.task_state_snapshot()


class GeneratorVLLMModelWrapper(BaseVLLMModelWrapper):
    """VLLM model wrapper for generator models."""
    
    @property
    def model_type(self) -> str:
        return "generator"
        
    def _get_model_kwargs(self) -> Dict[str, Any]:
        """Get model initialization arguments for generator."""
        return {
            **self.config.generator_vllm_config,        
            "enable_sleep_mode": self.enable_sleep_mode,
            "spec_beam_extension": self.config.spec_beam_extension,
            "prefix_aware_scheduling": self.config.prefix_aware_scheduling,
        }

    def generate(self, prompts: List[str], **kwargs) -> List[Dict[str, Any]]:
        if self.process:
            # Send generate request to process
            self.parent_conn.send({
                'action': 'generate',
                'prompts': prompts,
                'kwargs': kwargs
            })
            result = self.parent_conn.recv()
            if result.get('error'):
                raise RuntimeError(f"Failed to generate: {result['error']}")
            return result['result']
        else:
            results = self.model.generate_text(prompts, **kwargs)
            logger.info(f"Generator model generated {len(results)} results")
            return results


class VerifierVLLMModelWrapper(BaseVLLMModelWrapper):
    """VLLM model wrapper for verifier models."""
    
    @property
    def model_type(self) -> str:
        return "verifier"
        
    def _get_model_kwargs(self) -> Dict[str, Any]:
        """Get model initialization arguments for verifier."""
        model_name = self.config.verifier_vllm_config["model"].rstrip("/")
        is_math_shepherd = model_name.endswith(
            "math-shepherd-mistral-7b-prm"
        )
        model_config = dict(self.config.verifier_vllm_config)
        apc_ledger = self.config.apc_ledger
        native_step_ledger = getattr(self.config, "native_step_ledger", False)
        if apc_ledger and native_step_ledger:
            raise ValueError("select either marker LAST or native STEP scoring")
        if is_math_shepherd:
            model_config["hf_overrides"] = {
                **model_config.get("hf_overrides", {}),
                "architectures": [MATH_SHEPHERD_ARCHITECTURE],
                "num_labels": 2,
            }
            cache_aware_step = native_step_ledger
            override_pooler_config = {
                "pooling_type": (
                    "LAST"
                    if cache_aware_step or apc_ledger
                    else "STEP"
                ),
                "softmax": True,
            }
            if not (cache_aware_step or apc_ledger):
                override_pooler_config["step_tag_id"] = (
                    MATH_SHEPHERD_STEP_TAG_ID
                )
            if cache_aware_step:
                model_config["hf_overrides"] = {
                    **model_config["hf_overrides"],
                    "siftkv_native_step_pooling": True,
                }
                model_config["worker_cls"] = (
                    "siftkv.native_step_pooling.CacheAwareStepPoolingWorker"
                )
        elif native_step_ledger:
            raise ValueError(
                "native STEP ledger currently supports Math-Shepherd only"
            )
        elif apc_ledger:
            if not model_name.endswith((
                "Skywork-o1-Open-PRM-Qwen-2.5-1.5B",
                "Skywork-o1-Open-PRM-Qwen-2.5-7B",
            )):
                raise ValueError("marker LAST scoring does not support this PRM")
            override_pooler_config = {
                "pooling_type": "LAST",
                "normalize": False,
                "softmax": False,
            }
        else:
            override_pooler_config = None
        if apc_ledger:
            if not model_config.get("enable_prefix_caching"):
                raise ValueError("marker LAST scoring requires prefix caching")
            if is_math_shepherd:
                # V0 APC rejects Mistral's sliding window. Scoring inputs are
                # capped at 4096 tokens, so disabling its 4096-token window
                # does not remove any attention available to these requests.
                if model_config.get("max_model_len", 4096) > 4096:
                    raise ValueError("Math-Shepherd APC supports up to 4096 tokens")
                model_config.setdefault("max_model_len", 4096)
                model_config["disable_sliding_window"] = True
            # V0 pooling otherwise indexes cache-miss hidden states using the
            # full prompt length, which is incorrect after an APC hit.
            model_config["worker_cls"] = (
                "siftkv.native_step_pooling.CacheAwareStepPoolingWorker"
            )
        return {
            **model_config,
            "enable_sleep_mode": self.enable_sleep_mode,
            "prefix_aware_scheduling": self.config.prefix_aware_scheduling,
            "task": "classify" if is_math_shepherd else "reward",
            "override_pooler_config": override_pooler_config,
            "apc_ledger": self.config.apc_ledger,
            "native_step_ledger": getattr(
                self.config, "native_step_ledger", False
            ),
        }

    def score(self, questions: List[str], outputs: List[List[str]], **kwargs) -> List[List[float]]:
        if self.process:
            # Send score request to process
            self.parent_conn.send({
                'action': 'score',
                'questions': questions,
                'outputs': outputs,
                'system_prompt': self.config.system_prompt,
                'kwargs': kwargs
            })
            result = self.parent_conn.recv()
            if result.get('error'):
                raise RuntimeError(f"Failed to score: {result['error']}")
            return result['result']
        else:
            scores = self.model.score_outputs(questions, outputs, self.config.system_prompt, **kwargs)
            return scores

    def score_exact(
        self, questions: List[str], outputs: List[List[str]], **kwargs
    ) -> List[List[float]]:
        if self.process:
            self.parent_conn.send({
                'action': 'score_exact',
                'questions': questions,
                'outputs': outputs,
                'system_prompt': self.config.system_prompt,
                'kwargs': kwargs,
            })
            result = self.parent_conn.recv()
            if result.get('error'):
                raise RuntimeError(f"Failed to score exactly: {result['error']}")
            return result['result']
        return self.model.score_outputs_exact(
            questions, outputs, self.config.system_prompt, **kwargs
        )

    @property
    def siftkv_enabled(self) -> bool:
        return self.config.siftkv.enabled

    @property
    def selection_conditioned(self) -> bool:
        return (
            self.siftkv_enabled
            and self.config.siftkv.payload_backend != "lmcache"
        )

    def init_context(self, problem_id: int, question: str) -> int:
        if not self.siftkv_enabled:
            raise RuntimeError("SiftKV is disabled")
        self._siftkv_runtime_stats = {}
        if self.process:
            self.parent_conn.send({
                'action': 'siftkv_init_context',
                'problem_id': problem_id,
                'question': question,
            })
            result = self.parent_conn.recv()
            if result.get('error'):
                raise RuntimeError(result['error'])
            return result['result']
        return self.model.siftkv_init_context(problem_id, question)

    def score_select(
        self,
        candidates: List[CandidateSpec],
        reducer: ReducerSpec,
        aggregation: str,
    ) -> ScoreSelectResult:
        if not self.siftkv_enabled:
            raise RuntimeError("SiftKV is disabled")
        if self.process:
            self.parent_conn.send({
                'action': 'siftkv_score_select',
                'candidates': candidates,
                'reducer': reducer,
                'aggregation': aggregation,
            })
            result = self.parent_conn.recv()
            if result.get('error'):
                raise RuntimeError(result['error'])
            score_select_result = result['result']
        else:
            score_select_result = self.model.siftkv_score_select(
                candidates, reducer, aggregation
            )
        self._siftkv_runtime_stats = dict(score_select_result.runtime_stats)
        return score_select_result

    def score_candidates(
        self,
        candidates: List[CandidateSpec],
        aggregation: str,
    ) -> ScoreSelectResult:
        if self.selection_conditioned or not self.siftkv_enabled:
            raise RuntimeError("generic candidate scoring requires LMCache mode")
        if self.process:
            self.parent_conn.send({
                'action': 'lmcache_score_candidates',
                'candidates': candidates,
                'aggregation': aggregation,
            })
            result = self.parent_conn.recv()
            if result.get('error'):
                raise RuntimeError(result['error'])
            score_result = result['result']
        else:
            score_result = self.model.siftkv_score_candidates(
                candidates, aggregation
            )
        self._siftkv_runtime_stats = dict(score_result.runtime_stats)
        return score_result

    def release_handles(self, handle_ids: List[int]) -> Dict[str, float | int]:
        if self.selection_conditioned or not self.siftkv_enabled:
            raise RuntimeError("generic handle release requires LMCache mode")
        if not handle_ids:
            return dict(self._siftkv_runtime_stats)
        if self.process:
            self.parent_conn.send({
                'action': 'lmcache_release_handles',
                'handle_ids': handle_ids,
            })
            result = self.parent_conn.recv()
            if result.get('error'):
                raise RuntimeError(result['error'])
            runtime_stats = dict(result['result'])
        else:
            runtime_stats = self.model.siftkv_release_handles(handle_ids)
        self._siftkv_runtime_stats = runtime_stats
        return runtime_stats

    @property
    def siftkv_runtime_stats(self) -> Dict[str, float | int]:
        has_runtime_stats = (
            getattr(self.config, "apc_ledger", False)
            or getattr(self.config, "native_step_ledger", False)
        )
        if has_runtime_stats and self.process:
            self.parent_conn.send({'action': 'verifier_runtime_stats'})
            result = self.parent_conn.recv()
            if result.get('error'):
                raise RuntimeError(result['error'])
            return dict(result.get('result', {}))
        if has_runtime_stats and self.model is not None:
            return self.model.verifier_runtime_stats()
        return dict(getattr(self, "_siftkv_runtime_stats", {}))

    def release_search(self, problem_id: int) -> None:
        if not self.siftkv_enabled:
            return
        if self.process:
            self.parent_conn.send({
                'action': 'siftkv_release_search',
                'problem_id': problem_id,
            })
            result = self.parent_conn.recv()
            if result.get('error'):
                raise RuntimeError(result['error'])
        else:
            self.model.siftkv_release_search(problem_id)

class ProcessTokenizerWrapper:
    """Wrapper for tokenizer functionality when using process-based models."""
    
    def __init__(self, parent_conn):
        self.parent_conn = parent_conn
        
    def apply_chat_template(self, conversations, add_generation_prompt=True, continue_final_message=False, tokenize=False):
        """Apply chat template through the process."""
        self.parent_conn.send({
            'action': 'apply_chat_template',
            'conversations': conversations,
            'add_generation_prompt': add_generation_prompt,
            'continue_final_message': continue_final_message,
            'tokenize': tokenize
        })
        result = self.parent_conn.recv()
        return result.get('result')
        
    def tokenize(self, text):
        """Tokenize text through the process."""
        self.parent_conn.send({
            'action': 'tokenize',
            'text': text
        })
        result = self.parent_conn.recv()
        return result.get('tokens', [])
        
    def encode(self, text):
        """Encode text to token IDs through the process."""
        self.parent_conn.send({
            'action': 'encode',
            'text': text
        })
        result = self.parent_conn.recv()
        return result.get('token_ids', [])
    
    def decode(self, token_ids):
        """Decode token IDs to text through the process."""
        self.parent_conn.send({
            'action': 'decode',
            'token_ids': token_ids
        })
        result = self.parent_conn.recv()
        return result.get('text', '')
