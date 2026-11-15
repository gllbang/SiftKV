"""Cache-aware vLLM V0 pooling for marker LAST and native STEP scoring."""

from __future__ import annotations

import dataclasses
from typing import Optional

import torch

from vllm.model_executor.layers.pooler import StepPool
from vllm.model_executor.pooling_metadata import PoolingMetadata
from vllm.sequence import SequenceGroupMetadata
from vllm.worker.model_runner_base import (
    ModelRunnerBase,
    ModelRunnerWrapperBase,
)
from vllm.worker.worker import Worker


class CacheAwareStepPool(StepPool):
    """Apply a STEP mask to only the tokens computed on this cache miss."""

    def get_prompt_token_ids(
        self,
        pooling_metadata: PoolingMetadata,
    ) -> list[torch.Tensor]:
        token_ids = []
        for seq_data, query_len in zip(
            pooling_metadata.seq_data.values(),
            pooling_metadata.prompt_lens,
            strict=True,
        ):
            full_prompt = seq_data.prompt_token_ids
            if query_len < 0 or query_len > len(full_prompt):
                raise ValueError(
                    f"invalid pooling query length {query_len} for "
                    f"{len(full_prompt)} prompt tokens"
                )
            query_token_ids = full_prompt[-query_len:] if query_len else ()
            token_ids.append(torch.tensor(query_token_ids))
        return token_ids


class CacheAwarePoolingModelRunner(ModelRunnerWrapperBase):
    """Give the pooler query lengths instead of full attention lengths."""

    def __init__(self, model_runner: ModelRunnerBase):
        super().__init__(model_runner)

    def prepare_model_input(
        self,
        seq_group_metadata_list: list[SequenceGroupMetadata],
        virtual_engine: int = 0,
        finished_requests_ids: Optional[list[str]] = None,
    ):
        model_input = self.model_runner.prepare_model_input(
            seq_group_metadata_list,
            virtual_engine,
            finished_requests_ids,
        )
        if model_input.query_lens is None:
            raise RuntimeError("pooling model input omitted query lengths")
        pooling_metadata = self.model_runner._prepare_pooling(
            seq_group_metadata_list,
            model_input.query_lens,
        )
        return dataclasses.replace(
            model_input,
            pooling_metadata=pooling_metadata,
        )


class CacheAwareStepPoolingWorker(Worker):
    """Install the cache-aware pooling runner without patching vLLM."""

    def __init__(
        self,
        vllm_config,
        local_rank: int,
        rank: int,
        distributed_init_method: str,
        is_driver_worker: bool = False,
        model_runner_cls=None,
    ) -> None:
        if model_runner_cls is not None:
            raise ValueError("nested model-runner wrappers are unsupported")
        super().__init__(
            vllm_config=vllm_config,
            local_rank=local_rank,
            rank=rank,
            distributed_init_method=distributed_init_method,
            is_driver_worker=is_driver_worker,
            model_runner_cls=CacheAwarePoolingModelRunner,
        )
