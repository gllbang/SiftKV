# SiftKV

SiftKV implements selection-conditioned KV-cache reuse for verifier-guided language-model continuation.

## Setup

```bash
python -m venv .venv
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

## Baseline PRM prefix caching

The `vllm_tts` and `baseline` (FastTTS) modes enable PRM automatic prefix caching
(APC). vLLM 0.9.2 disables APC for `STEP` and `ALL` pooling, so these modes score
prefixes ending at each reward marker with `LAST` pooling and reconstruct the
full step-score trajectory. Repeated marker prefixes share a score ledger;
distinct prefixes use vLLM's KV prefix cache. Math-Shepherd keeps its two-label
softmax, and Skywork keeps its scalar reward head and sigmoid. The V0 pooling
runner uses cache-miss query lengths when selecting the final hidden state.
Math-Shepherd inputs remain capped at 4096 tokens, within its attention window.
Initialization fails if vLLM disables the requested APC setting.

This changes the baseline scoring requests and timing. Regenerate the manifest
and rerun baseline measurements before comparing performance with older runs.
GPU validation should compare step scores against the original uncached PRM
path within an explicit numerical tolerance and confirm KV prefix-cache hits;
score-ledger hits alone do not demonstrate KV-cache reuse.
