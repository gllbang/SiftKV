"""vLLM sequence-classification adapter for the Math-Shepherd PRM."""

from collections.abc import Iterable

import torch
from vllm.model_executor.models.adapters import as_seq_cls_model
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.llama import LlamaForCausalLM
from vllm.model_executor.models.registry import ModelRegistry
from vllm.model_executor.models.utils import AutoWeightsLoader


MATH_SHEPHERD_ARCHITECTURE = "MathShepherdForSequenceClassification"
MATH_SHEPHERD_BAD_TOKEN = "▁-"
MATH_SHEPHERD_GOOD_TOKEN = "▁+"
MATH_SHEPHERD_BAD_TOKEN_ID = 387
MATH_SHEPHERD_GOOD_TOKEN_ID = 648
MATH_SHEPHERD_STEP_TAG_ID = 12902


_MathShepherdSequenceClassifier = as_seq_cls_model(LlamaForCausalLM)


class MathShepherdForSequenceClassification(
    _MathShepherdSequenceClassifier
):
    """Llama classifier backed by the original good/bad LM-head rows."""

    def __init__(self, *, vllm_config, prefix: str = "", **kwargs):
        super().__init__(vllm_config=vllm_config, prefix=prefix, **kwargs)
        self.quant_config = vllm_config.quant_config
        if getattr(
            vllm_config.model_config.hf_config,
            "siftkv_native_step_pooling",
            False,
        ):
            from siftkv.native_step_pooling import CacheAwareStepPool

            self._pooler = CacheAwareStepPool(
                normalize=False,
                softmax=True,
                step_tag_id=MATH_SHEPHERD_STEP_TAG_ID,
            )

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> set[str]:
        self.lm_head = ParallelLMHead(
            self.config.vocab_size,
            self.config.hidden_size,
            quant_config=self.quant_config,
        )
        loaded_weights = AutoWeightsLoader(self).load_weights(weights)
        token_rows = self.lm_head.weight.data[
            [MATH_SHEPHERD_GOOD_TOKEN_ID, MATH_SHEPHERD_BAD_TOKEN_ID]
        ].to(device=self.score.weight.device, dtype=self.score.weight.dtype)
        self.score.weight.data.copy_(token_rows)
        del self.lm_head
        loaded_weights.add("score.weight")
        loaded_weights.discard("lm_head.weight")
        return loaded_weights


def register_math_shepherd_model() -> None:
    """Register lazily so vLLM inspection remains subprocess-safe."""
    if MATH_SHEPHERD_ARCHITECTURE in ModelRegistry.get_supported_archs():
        return
    ModelRegistry.register_model(
        MATH_SHEPHERD_ARCHITECTURE,
        "models.math_shepherd_vllm:MathShepherdForSequenceClassification",
    )
