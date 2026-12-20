"""
Script for evaluating Molmo2 models
"""

import argparse
import logging
from dataclasses import replace
from typing import cast

import torch.cuda
from omegaconf import OmegaConf

from fodi.diffusion.remaskers import RemaskingConfig
from fodi.eval.eval_utils import get_evaluation
from fodi.models.model_config import BaseModelConfig
from fodi.models.molmo2.molmo2 import Molmo2Config
from fodi.util import (
    clean_opt,
    prepare_torchrun_environment, select_checkpoint, resource_path, )

from fodi.eval.model_evaluator import DatasetEvaluatorConfig, EvalConfig

log = logging.getLogger(__name__)


MAIN_EVAL_TASKS = [
    "charxiv_reasoning",
    "charxiv_descriptive",
    "capability",
    "ai2_diagram_v2_mix_transparent:test",
    "real_world_qa_no_instruction:test",
    "mmmu_test",
    "blink",
    "cv_bench",
    "caption_qa:all",
]


def load_model_config(checkpoint_dir):
    """The checkpoint's model config with the image and sequence budgets used for evaluation"""
    model_cfg_path = resource_path(select_checkpoint(checkpoint_dir), "config.yaml")

    model_cfg = BaseModelConfig.load(model_cfg_path, key="model", validate_paths=False)
    if isinstance(model_cfg, Molmo2Config):
        if model_cfg.mm_preprocessor.image is not None:
            model_cfg.mm_preprocessor.image.max_crops = max(model_cfg.mm_preprocessor.image.max_crops, 24)
            model_cfg.mm_preprocessor.image.max_images = 20
        model_cfg.llm.max_sequence_length = 64000
    else:
        raise NotImplementedError(f"{type(model_cfg).__name__} is not part of this release")
    return model_cfg


def main():
    prepare_torchrun_environment()

    parser = argparse.ArgumentParser(prog="Evaluate a model on downstream tasks")
    parser.add_argument("checkpoint", nargs="+",
                        help="Checkpoint to evaluate, should contain a config file and unshared model file")
    parser.add_argument("--max_examples", type=int, default=-1,
                        help="Maximum number of examples to evaluate")
    parser.add_argument("--device_batch_size", default="4b-default")
    parser.add_argument("--eval_name",
                        help="Name to use as a prefix when saving results")
    parser.add_argument("--overwrite", action="store_true",
                        help="Recompute evaluations that already have a metrics file instead "
                             "of returning the cached metrics")
    parser.add_argument("--max_new_tokens", type=int, default=None,
                        help="Override max new tokens, otherwise use task-specific default")
    parser.add_argument("--num_workers", default=4, type=int)
    parser.add_argument("--tasks", default="single_image_test")
    parser.add_argument("--remask", type=str, default="top_k", choices=["top_k", "threshold"])
    parser.add_argument("--top_k", type=int, default=1,
                        help="Tokens unmasked per pass under --remask=top_k (the least per pass under "
                             "threshold); the results directory carries it as top_<k>")

    args, other_args = parser.parse_known_args()

    tasks = []
    for task_name in args.tasks.split(","):
        if task_name in ["single_image_test"]:
            tasks += MAIN_EVAL_TASKS
        else:
            tasks += [task_name]
    if not tasks:
        raise ValueError()

    inf_evaluators = []
    for task in {k: None for k in tasks}:
        base_config = get_evaluation(name=task, seq_len=None, max_examples=args.max_examples,
                                     num_workers=args.num_workers)
        if args.device_batch_size == "4b-default":
            # task-specific default
            if task in MAIN_EVAL_TASKS:
                device_batch_size = 12
            else:
                device_batch_size = 4
        elif args.device_batch_size == "8b-default":
            if task in MAIN_EVAL_TASKS:
                device_batch_size = 8
            else:
                device_batch_size = 2
        else:
            device_batch_size = int(args.device_batch_size)

        from fodi.diffusion.noisers import MASK_TOKEN_ID
        remasking_config = RemaskingConfig(
            top_k=args.top_k,
            eos_id=151645,
            mask_id=MASK_TOKEN_ID,
            remasking_type=args.remask,
            threshold=0.85,
        )

        eval_config = DatasetEvaluatorConfig(
            label=base_config.label,
            data=replace(base_config.data, pad=None),
            generative_evaluator=replace(
                base_config.evaluator,
                n_to_log=4,
                num_wandb_examples=10,
                save_predictions="_default",
            ),
            sampling=base_config.sampling,
            remasking=remasking_config,
            device_batch_size=device_batch_size,
            subset_num_batches=None,
            max_examples=args.max_examples,
            max_new_tokens=args.max_new_tokens or base_config.max_new_tokens,
        )
        inf_evaluators.append(eval_config)

    for checkpoint in args.checkpoint:
        log.info("*"*40)
        log.info(f"Starting checkpoint {checkpoint}")
        log.info("*"*40)
        checkpoint_dir = select_checkpoint(checkpoint)
        model_cfg = load_model_config(checkpoint_dir)

        diffusion_config = model_cfg.mm_preprocessor.diffusion_config
        if diffusion_config is not None:
            # The remasker finds the masked positions by the id the checkpoint fills them with
            for evaluation in inf_evaluators:
                if evaluation.remasking is not None:
                    evaluation.remasking.mask_id = diffusion_config.mask_token_id

        cfg = EvalConfig(
            evaluations=inf_evaluators,
            load_path=checkpoint_dir,
            console_log_interval=5,
            precision="amp_bf16",
            # bf16 weights as trained under FSDP; fp32 weights keep the residual stream fp32
            # under autocast and need 1.5x the memory: --load_bf16=false
            load_bf16=True,
            pbar=False,
            eval_name=args.eval_name,
            skip_if_metrics_cached=not args.overwrite,
            save_dir=None,
            model=model_cfg,
            save_to_checkpoint_dir=True,
        )

        config = OmegaConf.create(cfg)
        config.merge_with_dotlist([clean_opt(arg) for arg in other_args])
        cfg = cast(EvalConfig, OmegaConf.to_object(config))
        cfg.build().run()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
