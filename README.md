# SiftKV

SiftKV implements selection-conditioned KV-cache reuse for verifier-guided language-model continuation.

## Paper

[OpenReview](https://openreview.net/forum?id=jftJSgj4pU)

## Setup

SiftKV requires Python 3.11 (`>=3.11,<3.12`).

```bash
python3.11 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Install the pinned CUDA 12.6 / PyTorch 2.7.0 / vLLM 0.9.2 / LMCache 0.3.2 stack. Put the checkpoints named in `configs/spec.yaml` under `checkpoints/`, and provide the workload files under the paths specified by that configuration.

## Run

```bash
export SIFTKV_EXPERIMENT_GPU=0
export CUDA_VISIBLE_DEVICES=$SIFTKV_EXPERIMENT_GPU
export VLLM_ATTENTION_BACKEND=FLASHINFER
bash scripts/prepare_formal_workloads.sh
bash scripts/run_formal_matrix_resumable.sh
```

The matrix and all experiment parameters are in `configs/`. Generated data, logs, and results stay outside the source tree through `.gitignore`.
