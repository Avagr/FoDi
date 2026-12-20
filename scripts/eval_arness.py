"""Local and global AR-ness@k (DiffuCoder, arxiv.org/abs/2506.20639) of Molmo2 block-diffusion
checkpoints, measured on the captions they write for caption_qa (docs/arness.md).

One torchrun evaluates the checkpoints in sequence, each loaded as `eval_molmo2.py` loads it
and decoded one token per forward pass (top-k remasking with k = 1), the setting the
measures are defined for. A checkpoint's results go to
`predictions-ck<step>-caption_qa-all-top_1-arness/` next to it: `metrics.json` holds
`local_arness@k` and `global_arness@k`, the predictions JSON every caption with its tokens
and the forward pass that unmasked each of them (`unmask_pass`). The table printed at the
end adds, per block size, what a random order inside every block scores. A rerun reuses
existing results, `--overwrite` recomputes them. Other `--key=value` arguments override the
`EvalConfig`, as in `eval_molmo2.py`::

    torchrun --nproc-per-node=8 scripts/eval_arness.py \\
        results/v2/step1000 results/v2_vis/step1000 --device_batch_size=12
"""
import argparse
from dataclasses import replace
from typing import cast

import torch
from omegaconf import OmegaConf

from launch_scripts.eval_molmo2 import load_model_config
from fodi.diffusion.remaskers import RemaskingConfig
from fodi.eval.arness import random_order_arness
from fodi.eval.eval_utils import get_evaluation
from fodi.eval.model_evaluator import DatasetEvaluatorConfig, EvalConfig
from fodi.torch_util import get_global_rank
from fodi.util import clean_opt, prepare_torchrun_environment, select_checkpoint

TASK = "caption_qa:all"


def parse_ks(value):
    ks = [int(k) for k in value.split(",")]
    if min(ks) < 1:
        raise argparse.ArgumentTypeError(f"AR-ness@k is defined for k >= 1, got {value}")
    return ks


def main():
    prepare_torchrun_environment()

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", nargs="+", help="Molmo2 block-diffusion checkpoints to evaluate")
    parser.add_argument("--ks", type=parse_ks, default=[1, 2, 3, 4],
                        help="Comma-separated k of local and global AR-ness@k")
    parser.add_argument("--max_examples", type=int, default=-1)
    parser.add_argument("--device_batch_size", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true",
                        help="Recompute results that already exist")
    args, other_args = parser.parse_known_args()

    base_config = get_evaluation(
        name=TASK, seq_len=None, max_examples=args.max_examples, num_workers=4)
    evaluation = DatasetEvaluatorConfig(
        label=base_config.label,
        data=replace(base_config.data, pad=None),
        generative_evaluator=replace(
            base_config.evaluator, n_to_log=4, save_predictions="_default", save_tokens=True,
            arness_ks=args.ks),
        sampling=base_config.sampling,
        device_batch_size=args.device_batch_size,
        max_examples=args.max_examples,
        max_new_tokens=base_config.max_new_tokens,
    )
    measures = [(measure, k) for measure in ("local", "global") for k in args.ks]

    rows = []
    block_sizes = set()
    for checkpoint in args.checkpoints:
        checkpoint_dir = select_checkpoint(checkpoint)
        model_cfg = load_model_config(checkpoint_dir)
        diffusion_config = model_cfg.mm_preprocessor.diffusion_config
        if diffusion_config is None:
            raise ValueError(f"{checkpoint} is not a block-diffusion checkpoint")
        remasking = RemaskingConfig(
            top_k=1, remasking_type="top_k",
            threshold=0.85,  # not read by top-k remasking
            eos_id=151645,  # Qwen's <|im_end|>, as in eval_molmo2.py
            mask_id=diffusion_config.mask_token_id)
        cfg = EvalConfig(
            evaluations=[replace(evaluation, remasking=remasking)],
            load_path=checkpoint_dir,
            model=model_cfg,
            console_log_interval=5,
            precision="amp_bf16",
            load_bf16=True,
            pbar=False,
            eval_name="arness",
            skip_if_metrics_cached=not args.overwrite,
            save_to_checkpoint_dir=True,
        )
        config = OmegaConf.create(cfg)
        config.merge_with_dotlist([clean_opt(arg) for arg in other_args])
        metrics = cast(EvalConfig, OmegaConf.to_object(config)).build().run()
        torch.cuda.empty_cache()

        if get_global_rank() == 0:
            keys = [f"{evaluation.label}/{measure}_arness@{k}" for measure, k in measures]
            if any(key not in metrics for key in keys):
                raise ValueError(
                    f"The cached results of {checkpoint} have no AR-ness@k for every k of "
                    f"{args.ks}, recompute them with --overwrite")
            rows.append((checkpoint, diffusion_config.block_size, [metrics[key] for key in keys]))
            block_sizes.add(diffusion_config.block_size)

    if get_global_rank() == 0:
        for block_size in sorted(block_sizes):
            floors = [random_order_arness(block_size, k) for k in args.ks]
            rows.append(("random order inside every block", block_size,
                         [local for local, _ in floors] + [glob for _, glob in floors]))
        width = max(len(name) for name, _, _ in rows)
        columns = [f"{measure}@{k}" for measure, k in measures]
        print(f"\n{'checkpoint':<{width}}  block  " + "  ".join(f"{column:>9}" for column in columns))
        for name, block_size, values in rows:
            print(f"{name:<{width}}  {block_size:5d}  " + "  ".join(f"{v:9.3f}" for v in values))


if __name__ == "__main__":
    main()
