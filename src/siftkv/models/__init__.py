"""FastTTS model package with lazy engine imports."""

from .numbers import SPEC_BEAM_CANDIDATE_PRIORITY, WAITING_DEFAULT_PRIORITY

__all__ = [
    "BaseVLLMModelWrapper",
    "GeneratorVLLMModelWrapper",
    "VerifierVLLMModelWrapper",
    "TTSLLM",
    "GeneratorLLMEngine",
    "GeneratorLLMEngineV1",
    "VerifierLLMEngine",
    "SpecStopChecker",
    "SPEC_BEAM_CANDIDATE_PRIORITY",
    "WAITING_DEFAULT_PRIORITY",
]


def __getattr__(name):
    if name in {
        "BaseVLLMModelWrapper",
        "GeneratorVLLMModelWrapper",
        "VerifierVLLMModelWrapper",
    }:
        from . import vllm_wrapper
        return getattr(vllm_wrapper, name)
    if name == "TTSLLM":
        from .tts_llm import TTSLLM
        return TTSLLM
    if name == "GeneratorLLMEngine":
        from .generator_engine import GeneratorLLMEngine
        return GeneratorLLMEngine
    if name == "GeneratorLLMEngineV1":
        from .generator_engine_compat import GeneratorLLMEngineV1
        return GeneratorLLMEngineV1
    if name == "VerifierLLMEngine":
        from .verifier_engine import VerifierLLMEngine
        return VerifierLLMEngine
    if name == "SpecStopChecker":
        from .spec_stopchecker import SpecStopChecker
        return SpecStopChecker
    raise AttributeError(name)
