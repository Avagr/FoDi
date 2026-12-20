# FoDi

Code of the paper. Molmo2 → block-diffusion VLM, trained with focused masking.
Built on [Molmo2](https://github.com/allenai/molmo2) (see `NOTICE`).

## Setup

First, create a Python 3.12 environment with `torch` and `torchvision` built for your CUDA version. Then:

```bash
pip install -e ".[judge]"
```

Run everything from the repo root.

## Environment

```bash
export MOLMO_DATA_DIR=/path/to/data        # datasets + label stores go here
export HF_HOME=/path/to/hf_cache           # hub datasets, tokenizers
export WANDB_PROJECT=<project>             # training
export WANDB_ENTITY=<entity>               # training
export OPENAI_API_KEY=<key>                # LLM judge
export OPENAI_BASE_URL=<url>               # LLM judge, any OpenAI-compatible server
export JUDGE_MODEL=<model>                 # LLM judge, optional override
```

## Downloads

Base checkpoints (autoregressive Molmo2, start of training and teacher):

```bash
mkdir -p models
wget https://storage.googleapis.com/oe-training-public/Molmo2-1225/Molmo2-4B-SFT.tar
wget https://storage.googleapis.com/oe-training-public/Molmo2-1225/Molmo2-8B-SFT.tar
tar -xf Molmo2-4B-SFT.tar -C models
tar -xf Molmo2-8B-SFT.tar -C models
```

Download the datasets (training and evaluation):

```bash
python scripts/download_datasets.py all --n-procs 8
```

Some dataset downloads have to be done by hand:

- DocVQA: Task 1 from https://rrc.cvc.uab.es/?ch=17, unzip into `$MOLMO_DATA_DIR/torch_datasets/docqa`.
- AI2D needs the font `Arial.ttf` installed for exact reproducibility.

## Label stores

Per-token visual scores from a teacher model used for focused masking - built once per model and read from disk during training.
Datasets without a label store will raise a warning by default and fall back to uniform masking. Check the logs to make sure the visual stores are read (.

```bash
# 4B
OMP_NUM_THREADS=8 torchrun --nproc-per-node=4 scripts/build_visual_loss_store.py \
    --checkpoint models/Molmo2-4B-SFT --resume \
    --dataset pixmo_cap,pixmo_cap_qa,pixmo_ask_model_anything,a_okvqa_da,okvqa,ai2_diagram_v2_mix_transparent,text_vqa,cosyn_document,mantis_instruct_llava_665k_multi_multi_only_max2,cosyn_chart_exp,chart_qa_weighted,doc_qa

# 8B
OMP_NUM_THREADS=8 torchrun --nproc-per-node=4 scripts/build_visual_loss_store.py \
    --checkpoint models/Molmo2-8B-SFT --source visual_loss_8b --resume \
    --dataset pixmo_cap,pixmo_cap_qa,pixmo_ask_model_anything,a_okvqa_da,okvqa,ai2_diagram_v2_mix_transparent,text_vqa,cosyn_document,mantis_instruct_llava_665k_multi_multi_only_max2,cosyn_chart_exp,chart_qa_weighted,doc_qa
```

## Training

Example training launch scripts for a 4xGH200 single-node setup to reproduce the paper's results.

```bash
# FoDi 4B
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8 \
torchrun --nproc-per-node=4 launch_scripts/sft.py models/Molmo2-4B-SFT v5 \
    --wandb.name=fodi_4b --save_folder=results/fodi_4b --max_duration=1000 \
    --noise_type='mix[visual:0.75,complementary:0.25]' --diffusion.visual_amplification=1 \
    --label_sources=visual_loss --device_batch_size=8 \
    --diffusion.attention_bias_type=flex --diffusion.visual_independent_copies=true

# Uniform baseline 4B
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8 \
torchrun --nproc-per-node=4 launch_scripts/sft.py models/Molmo2-4B-SFT v5 \
    --wandb.name=uniform_4b --save_folder=results/uniform_4b --max_duration=1000 \
    --noise_type=uniform --diffusion.visual_amplification=1 \
    --label_sources=visual_loss --device_batch_size=8 \
    --diffusion.attention_bias_type=flex --diffusion.visual_independent_copies=true

# FoDi 8B
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8 \
torchrun --nproc-per-node=4 launch_scripts/sft.py models/Molmo2-8B-SFT v5 \
    --wandb.name=fodi_8b --save_folder=results/fodi_8b --max_duration=1000 \
    --noise_type='mix[visual:0.75,complementary:0.25]' --diffusion.visual_amplification=1 \
    --label_sources=visual_loss_8b --device_batch_size=4 \
    --diffusion.attention_bias_type=flex --diffusion.visual_independent_copies=true
```

- Uniform baseline 8B: FoDi 8B line with `--noise_type=uniform`.
- Amplifier λ: `--diffusion.visual_amplification=<λ>`.
- Focused fraction F: `--noise_type='mix[visual:F,complementary:1-F]'`.
- Slurm sbatch scripts: `sbatch scripts/slurm/fodi.sh <run name> v5 '<noise type>' <λ>` (8B: `fodi.sh`). Set `SBATCH_ACCOUNT`.

## Evaluation

```bash
# 4B checkpoint, one token per pass
OMP_NUM_THREADS=8 torchrun --nproc-per-node=4 launch_scripts/eval_molmo2.py \
    results/fodi_4b/step1000 --tasks=single_image_test --top_k=1

# 8B checkpoint
OMP_NUM_THREADS=8 torchrun --nproc-per-node=4 launch_scripts/eval_molmo2.py \
    results/fodi_8b/step1000 --tasks=single_image_test --top_k=1 --device_batch_size=8b-default

# Several checkpoints, several k (uses the GPUs in CUDA_VISIBLE_DEVICES)
CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/batch_eval.py \
    models/Molmo2-4B-SFT results/fodi_4b/step1000 results/uniform_4b/step1000 --top_ks 1 2 3 4
```

Results are written to dataset-specific directories in the checkpoint directory. Reruns do not recompute by default; use `--overwrite` if a recompute is desired.

## Scores

CharXiv, CaptionQA, and CAPability benchmarks need a separate LLM-as-a-judge pass.  The script `compile_metrics.py` can be used to aggregate all the benchmark results in a single table. 

```bash
python scripts/llm_judge_everything.py results/fodi_4b/step1000 results/uniform_4b/step1000
python scripts/compile_metrics.py fodi_4b uniform_4b --sampling top_1
```

## More

```bash
# AR-ness on CaptionQA captions
OMP_NUM_THREADS=8 torchrun --nproc-per-node=4 scripts/eval_arness.py \
    results/fodi_4b/step1000 results/uniform_4b/step1000 --device_batch_size=12

# Drop optimizer state from checkpoints (saves space on disk)
python scripts/compact_checkpoints.py results/

# Export for huggingface transformers
python -m scripts.convert_checkpoint results/fodi_4b/step1000 exports/fodi-4b

# Run tests (mostly AI-generated)
pip install -e ".[dev,judge]" && python -m pytest tests -q
```
# Acknowledgements

This repository is heavily based on the [Molmo2 repository](https://github.com/allenai/molmo2). Big thanks to AI2 and everyone involved for the open models and code!

# Citation

Please cite us as following:

```
@misc{agroskin2026focuseddiffusionimprovingdiffusion,
      title={Focused Diffusion: Improving Diffusion Vision-Language Models through Modality-Aware Masking}, 
      author={Alexander Agroskin and Hilde Kühne},
      year={2026},
      eprint={2612.27166},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.27166}, 
}
```