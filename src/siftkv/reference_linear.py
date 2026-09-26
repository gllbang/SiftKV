from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path


REFERENCE_WORKSPACE_BYTES = 8_519_680


@lru_cache(maxsize=1)
def _extension():
    from torch.utils.cpp_extension import load

    project_root = Path(__file__).resolve().parents[2]
    os.environ.setdefault(
        "TORCH_EXTENSIONS_DIR", str(project_root / ".torch_extensions")
    )
    return load(
        name="siftkv_reference_cublaslt",
        sources=[str(Path(__file__).parent / "csrc/forced_cublaslt.cpp")],
        extra_ldflags=["-lcublasLt"],
        verbose=False,
    )


def reference_shape_linear(
    input_tensor, weight, bias, reference_rows, workspace
):
    """Run BF16 linear with cuBLASLt's reference-row algorithm choice."""
    return _extension().linear_reference(
        input_tensor, weight, bias, reference_rows, workspace
    )
