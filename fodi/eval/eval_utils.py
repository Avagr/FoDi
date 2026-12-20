from fodi.data.data_loader import DataLoaderConfig
from fodi.eval.inf_evaluator import EvaluatorConfig, InfDatasetEvaluatorConfig


def get_evaluator(name) -> EvaluatorConfig:
    """Gets the default evaluator for task `name`"""
    if name.startswith("charxiv"):
        # relaxed_correctness/em are offline proxies; the official LLM-graded score is
        # computed afterwards over predictions.json by scripts/llm_judge_everything.py
        return EvaluatorConfig(vqa_eval="relaxed_correctness,em")
    elif name in [
        "ai2_diagram_v2_mix_transparent",
    ]:
        return EvaluatorConfig(vqa_eval="mc_ai2d_opaque,mc_ai2d_transparent")
    elif name.startswith("mmmu"):
        return EvaluatorConfig(vqa_eval="mmmu_score")
    elif name.startswith("real_world_qa"):
        return EvaluatorConfig(vqa_eval="real_world_qa_score")
    elif name in ["blink", "cv_bench"]:
        # Official breakdowns (McBenchEval)
        return EvaluatorConfig(mc_bench_eval=name)
    elif name in [
        # scored offline against the official QA protocol by scripts/llm_judge_everything.py
        "caption_qa",
        # judged offline per view by scripts/llm_judge_everything.py
        "capability",
    ] or name.startswith("capability_1in"):
        # No metrics, but still save prediction file
        return EvaluatorConfig()
    else:
        raise NotImplementedError(f"The evaluation task {name} is not part of this release")


def get_default_max_tokens(name):
    if name == "caption_qa":
        # the official captioner caps captions at 500 tokens
        return 512
    if name == "capability" or name.startswith("capability_1in"):
        # one elaborate paragraph covering the nine annotated facets, the caption_qa budget
        return 512
    if name.startswith("charxiv"):
        max_new_tokens = 256
    elif name in ["blink", "cv_bench"]:
        max_new_tokens = 32  # an option letter with its text
    elif name in ["real_world_qa_no_instruction"]:
        # A number, a span or an option; under block diffusion a batch decodes until its
        # slowest row has an EOS, so the 256-token fallback let one row without EOS cost
        # 33 blocks (docs/decode_performance.md)
        max_new_tokens = 64
    elif name == "mmmu_test":
        max_new_tokens = 64
    elif name in [
        "ai2_diagram_v2_mix_transparent",
    ]:
        max_new_tokens = 32
    else:
        max_new_tokens = 256
    return max_new_tokens


def get_evaluation(
    name,
    seq_len,
    max_examples,
    num_workers=2,
    device_batch_size=None,
    persistent_workers=False,
    include_image=False,
    num_wandb_examples=32,
    remasking=None,
) -> InfDatasetEvaluatorConfig:
    """Gets the default evaluation config for task (or task:split string) `name`"""
    if ":" in name:
        name, split = name.split(":")
    else:
        split = None

    eval_only_tasks = [
        "mmmu",
    ]
    eval_only_tasks += [task_name + "_test" for task_name in eval_only_tasks]
    if name in eval_only_tasks:
        task_name = name + "_test" if not name.endswith("_test") else name
    else:
        task_name = name
    test_eval_tasks = [
        "cv_bench",
        "capability",
    ]
    if split is None:
        split = "test" if task_name in test_eval_tasks or task_name.startswith("capability_1in") else "validation"

    ds = DataLoaderConfig(
        dataset=task_name,
        sequence_length=seq_len,
        split=split,
        shuffle=True,
        # Both evaluators run the whole split for `max_examples <= 0`
        drop_last=max_examples is not None and max_examples > 0,
        num_workers=num_workers,
        pad="to_max",
        pin_memory=True,
        seed=691203,
        persistent_workers=persistent_workers,
    )

    evaluator = get_evaluator(name)
    evaluator.num_wandb_examples = num_wandb_examples
    evaluator.n_to_log = 0
    evaluator.save_predictions = None

    max_new_tokens = get_default_max_tokens(name)

    if "ai2_diagram" in name:
        label = "ai2_diagram"
    else:
        label = name

    return InfDatasetEvaluatorConfig(
        max_examples=max_examples,
        device_batch_size=device_batch_size,
        max_new_tokens=max_new_tokens,
        evaluator=evaluator,
        label=label,
        data=ds,
        console_log_interval="${console_log_interval}",  # Use log interval in top-level config
        include_image=include_image,
        # Iterative-decoding parameters, required for generative eval of
        # diffusion models (`RemaskingConfig`); ignored by AR models
        remasking=remasking,
    )
