"""FastTTS search package with lazy strategy imports."""

from .beam import Beam
from .utils import aggregate_scores, build_conversation

__all__ = [
    "Beam",
    "beam_search",
    "dvts_search",
    "dynamic_branching_search",
    "vg_search",
    "build_conversation",
    "aggregate_scores",
]


def __getattr__(name):
    if name == "beam_search":
        from .beam_search import beam_search
        return beam_search
    if name == "dvts_search":
        from .dvts import dvts_search
        return dvts_search
    if name == "dynamic_branching_search":
        from .dynamic_branching import dynamic_branching_search
        return dynamic_branching_search
    if name == "vg_search":
        from .vg_search import vg_search
        return vg_search
    raise AttributeError(name)
