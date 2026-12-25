# SiftKV

SiftKV implements selection-conditioned KV-cache reuse for verifier-guided language-model continuation.

## Relation to FastTTS

SiftKV includes a FastTTS-compatible baseline and selected adapted components for comparison. The related paper and artifact are [*FastTTS: Accelerating Test-Time Scaling for Edge LLM Reasoning*](https://doi.org/10.5281/zenodo.17943373) by Mark Cheney. Adapted source files retain their original attribution and license notices. See [NOTICE.md](NOTICE.md) for the license boundaries.

## License

Original code in this repository is licensed under MIT. Files with their own license or copyright notices retain those terms.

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
