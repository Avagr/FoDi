"""The trainer, the evaluation subsystem and the result scripts of this repository against the
research code they were cut from

The same inputs go through `olmo` (the molmo2 repository) and through `fodi`, and the outputs
have to be equal, not close: the evaluation config and the metrics of every paper task, the
results directories and the check of cached results, a training run of a tiny module (loss,
logged metrics, learning rates, weights), a sharded checkpoint written by `olmo` and read by
`fodi`, the judge requests and score files, and the table of `compile_metrics.py`.

Needs `olmo` importable; skipped otherwise. No model, data, GPU or judge is used: predictions
are synthetic, with the metadata the datasets emit, and the judge is a fake client.
"""
import dataclasses
import importlib
import importlib.util
import inspect
import itertools
import json
import pickle
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import wandb
from omegaconf import OmegaConf as om
from torch import nn

olmo = pytest.importorskip("olmo")

REPOS = {"olmo": Path(olmo.__file__).parents[1], "fodi": Path(__file__).resolve().parents[2]}
TASKS = [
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
EOS = 2


def module(package: str, name: str):
    return importlib.import_module(f"{package}.{name}")


def script(package: str, path: str):
    """A script of the package's repository, loaded under a name of its own"""
    path = REPOS[package] / path
    spec = importlib.util.spec_from_file_location(f"{package}_{path.stem}", path)
    loaded = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = loaded
    spec.loader.exec_module(loaded)
    return loaded


def both(function):
    return function("olmo"), function("fodi")


# ---------------------------------------------------------------------------------------------
# Evaluation configs and evaluators
# ---------------------------------------------------------------------------------------------

def test_the_task_group_is_the_same():
    reference, release = both(lambda package: script(package, "launch_scripts/eval_molmo2.py"))
    assert reference.MAIN_EVAL_TASKS == release.MAIN_EVAL_TASKS == TASKS


@pytest.mark.parametrize("task", TASKS + ["capability_1in5", "mmmu", "real_world_qa_no_instruction"])
def test_get_evaluation(task):
    reference, release = both(lambda package: module(package, "eval.eval_utils").get_evaluation(
        name=task, seq_len=None, max_examples=-1, num_workers=4))

    for field in ["label", "max_new_tokens", "max_examples", "device_batch_size", "console_log_interval",
                  "include_image", "remasking", "subset_num_batches"]:
        assert getattr(reference, field) == getattr(release, field), field
    assert dataclasses.asdict(reference.sampling) == dataclasses.asdict(release.sampling)
    for field in ["dataset", "split", "sequence_length", "shuffle", "drop_last", "num_workers", "pad",
                  "pin_memory", "seed", "persistent_workers"]:
        assert getattr(reference.data, field) == getattr(release.data, field), field

    flags, kept = dataclasses.asdict(reference.evaluator), dataclasses.asdict(release.evaluator)
    assert {k: flags[k] for k in kept} == kept
    # None of the evaluators that the release lacks is switched on
    defaults = dataclasses.asdict(type(reference.evaluator)())
    assert {k: v for k, v in flags.items() if k not in kept} == {
        k: v for k, v in defaults.items() if k not in kept}


def test_a_task_outside_the_release_is_refused():
    with pytest.raises(NotImplementedError, match="chart_qa is not part of this release"):
        module("fodi", "eval.eval_utils").get_evaluation("chart_qa", seq_len=None, max_examples=-1)


class CharTokenizer:
    """One token per character, so that prompts and predictions decode to given texts"""
    eos_token_id = EOS
    adds_space = False

    @staticmethod
    def encode(text):
        return np.array([ord(c) for c in text] + [EOS])

    @staticmethod
    def decode(ids):
        return "".join(chr(i) for i in ids if i != EOS)


IMAGE = "<im_start>" + ("<im_patch>" * 3 + "<im_col>") * 2 + "<im_end>"
CAPTION_QUESTION = dict(
    question="What color is the cat?", choices=["Red", "Black"], answer="Black", gt_index=1,
    category=["Attribute - Color"], source="gpt4o", cannot_option=True, perm=[2, 1, 0],
    n_original_choices=2)


def examples(task, blink_names):
    """(metadata as the task's dataset and the formatter emit it, response) pairs: right, wrong
    and unparseable answers"""
    def rows(metadata, *responses):
        return [(dict(metadata, example_id=f"{metadata['example_id']}_{i}"), response)
                for i, response in enumerate(responses)]

    name = task.split(":")[0]
    if name == "charxiv_reasoning":
        number = dict(example_id="12", answer="0.25", charxiv_inst_category=4, raw_question="How much?", category="cs")
        text = dict(example_id="13", answer="Blue", charxiv_inst_category=1, raw_question="Which line?", category="math")
        return rows(number, "0.25", "0.26", "0.5", "25%") + rows(
            text, "blue", "The blue line\nAnswer: blue", "red\nblue\nred", "")
    if name == "charxiv_descriptive":
        title = dict(example_id="12", answer="My Title", charxiv_qid=1, category="cs")
        return rows(title, "My Title", "my title", "Title", "The title is My Title")
    if name == "ai2_diagram_v2_mix_transparent":
        letters = dict(example_id="q", image_id="1.png", abc_label=True, option_names=["A", "B", "C", "D"], answer_idx=1)
        words = dict(example_id="w", image_id="2.png", abc_label=False, has_transparent_box=False,
                     option_names=["stem", "leaf", "root"], answer_idx=2)
        return (rows(dict(letters, has_transparent_box=True), "B", "b", "C", "The answer is B")
                + rows(dict(letters, has_transparent_box=False), "B", "D", "B.")
                + rows(words, "root", "leaf", "roots", "the root of the plant"))
    if name == "real_world_qa_no_instruction":
        letter = dict(example_id="mc", answer="B", question_type="multiple_choice", prompt=(
            "Where is the car? Please answer directly with only the letter of the correct option and nothing else."))
        short = dict(example_id="short", answer="2", question_type="short_answer", prompt=(
            "How many cars? Please answer directly with a single word or number."))
        return rows(letter, "B", "C", "b.", "The car is on the left") + rows(short, "2", "two", "Three", "2.")
    if name in ["mmmu", "mmmu_test"]:
        choice = dict(example_id="validation_Art", answer="B", question_type="multiple-choice",
                      options=["red", "green", "blue", "black"])
        open_ended = dict(example_id="validation_Math", answer="3.5", question_type="open")
        return rows(choice, "B", "(C)", "green", "I cannot tell", "no idea", "?", "It is A or D") + rows(
            open_ended, "3.5", "The answer is 4", "about 3.50 meters", "")
    if name == "blink":
        out = []
        for i, sub_task in enumerate(blink_names):
            metadata = dict(example_id=f"val_{sub_task}", sub_task=sub_task.replace("_", " "), answer="AB"[i % 2],
                            answer_idx=i % 2, options=["the first image", "the second image"])
            out += rows(metadata, "(A)", "B", "the second image", "I cannot tell", "unknown")
        return out
    if name == "cv_bench":
        out = []
        for i, (source, kind) in enumerate([("ADE20K", "Count"), ("COCO", "Count"), ("COCO", "Relation"),
                                            ("Omni3D", "Depth"), ("Omni3D", "Distance")]):
            metadata = dict(example_id=i, source=source, task=kind, option_names=["A", "B", "C"],
                            answer_idx=i % 3, options=["2", "3", "4"])
            out += rows(dict(metadata, example_id=str(i)), "A", "(B)", "C", "four")
        return out
    if name == "caption_qa":
        metadata = dict(example_id="nat", example_index=0, domain="natural", n_images=1,
                        questions_json=json.dumps([CAPTION_QUESTION], ensure_ascii=False))
        return rows(metadata, "A black cat on a sofa.", "A cat.\nIt sleeps.") + rows(
            dict(metadata, example_id="doc", domain="document"), "An invoice.")
    assert name.startswith("capability")
    return (rows(dict(example_id="object_number", view="object_number", annotation='{"red birdcage": 2}'),
                 "Two red birdcages hang.", "A room.")
            + rows(dict(example_id="scene", view="scene", annotation="park"), "A park.", "")
            + rows(dict(example_id="camera_angle", view="camera_angle", annotation="low angle"),
                   "Shot from a low angle."))


def one_process_gather(obj, object_gather_list=None, dst=0):
    object_gather_list[0] = obj


@pytest.mark.parametrize("task", TASKS + ["capability_1in5"])
def test_evaluators(task, tmp_path, monkeypatch):
    monkeypatch.setattr(torch.distributed, "gather_object", one_process_gather)

    def run(package):
        blink_names = module(package, "data.academic_multi_image_datasets").BLINK.NAMES
        pairs = examples(task, blink_names)
        prompts = [f"{IMAGE} {metadata.get('prompt', 'Question?')}" for metadata, _ in pairs]
        responses = [response for _, response in pairs]
        predictions = dict(
            predictions=[CharTokenizer.encode(response) for response in responses],
            prompts=[CharTokenizer.encode(prompt) for prompt in prompts],
            predictions_text=responses,
            prompts_text=prompts,
        )
        evaluation = module(package, "eval.eval_utils").get_evaluation(
            name=task, seq_len=None, max_examples=-1, num_workers=4)
        # The settings of launch_scripts/eval_molmo2.py
        config = dataclasses.replace(
            evaluation.evaluator, n_to_log=4, num_wandb_examples=10, save_predictions="_default")
        save_dir = tmp_path / package
        evaluator = config.build(default_save_dir=str(save_dir))
        # MMMU and BLINK draw a random option for an answer they cannot parse
        random.seed(6198)
        metrics = evaluator(predictions, [metadata for metadata, _ in pairs], CharTokenizer(), torch.device("cpu"))
        metrics = {k: v.html if isinstance(v, wandb.Html) else v for k, v in metrics.items()}
        return metrics, json.loads((save_dir / "predictions.json").read_text())

    (reference, reference_rows), (release, release_rows) = both(run)
    assert list(reference) == list(release)
    assert reference == release
    assert reference_rows == release_rows
    # the image tokens of the prompt are shown as their number
    assert "&lt;im_patch&gt;[8]" in release["prediction_table"]


# ---------------------------------------------------------------------------------------------
# Results directories and cached results
# ---------------------------------------------------------------------------------------------

def dataset_evaluation(package, task, remasking="top_1", **settings):
    """The `DatasetEvaluatorConfig` launch_scripts/eval_molmo2.py builds for a task"""
    base = module(package, "eval.eval_utils").get_evaluation(
        name=task, seq_len=None, max_examples=settings.get("max_examples", -1), num_workers=4)
    if remasking is not None:
        remasking_type, _, top_k = remasking.partition("_")
        remasking = module(package, "diffusion.remaskers").RemaskingConfig(
            top_k=int(top_k or 1), eos_id=151645, mask_id=module(package, "diffusion.noisers").MASK_TOKEN_ID,
            remasking_type="top_k" if remasking_type == "top" else remasking_type, threshold=0.85)
    arguments = dict(
        label=base.label,
        data=dataclasses.replace(base.data, pad=None),
        generative_evaluator=dataclasses.replace(
            base.evaluator, n_to_log=4, num_wandb_examples=10, save_predictions="_default"),
        sampling=base.sampling,
        remasking=remasking,
        device_batch_size=12,
        subset_num_batches=None,
        max_examples=-1,
        max_new_tokens=base.max_new_tokens,
    )
    arguments.update(settings)
    return module(package, "eval.model_evaluator").DatasetEvaluatorConfig(**arguments)


def model_evaluator(package, evaluation, load_path, **settings):
    evaluator = module(package, "eval.model_evaluator")
    return evaluator.ModelEvaluator(evaluator.EvalConfig(
        evaluations=[evaluation], load_path=str(load_path), save_to_checkpoint_dir=True,
        precision="amp_bf16", load_bf16=True, pbar=False, **settings))


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("remasking", ["top_1", "top_2", "top_4", "threshold", None])
@pytest.mark.parametrize("eval_name", [None, "arness"])
def test_results_directory(task, remasking, eval_name, tmp_path):
    def save_dir(package, load_path):
        evaluation = dataset_evaluation(package, task, remasking)
        return model_evaluator(package, evaluation, load_path, eval_name=eval_name).get_save_dir(evaluation)

    name, _, split = task.partition(":")
    split = split or {"capability": "test", "cv_bench": "test"}.get(name, "validation")
    suffix = f"{name}-{split}" + (f"-{remasking}" if remasking else "") + (f"-{eval_name}" if eval_name else "")
    for load_path, expected in [
        (tmp_path / "run" / "step1000", tmp_path / "run" / f"predictions-ck1000-{suffix}"),
        (f"{tmp_path}/run/step1000/", tmp_path / "run" / f"predictions-ck1000-{suffix}"),
        (tmp_path / "models" / "base", tmp_path / "models" / f"predictions-{suffix}"),
    ]:
        assert save_dir("olmo", load_path) == save_dir("fodi", load_path) == str(expected)


@pytest.mark.parametrize("eval_name", [None, "smoke"])
def test_the_top_k_results_of_earlier_runs_are_the_k_1_cache(eval_name, tmp_path):
    legacy = tmp_path / "run" / ("predictions-ck1000-cv_bench-test-top_k" + (f"-{eval_name}" if eval_name else ""))
    legacy.mkdir(parents=True)
    for remasking, expected in [("top_1", str(legacy)),
                                ("top_2", str(legacy.with_name(legacy.name.replace("top_k", "top_2"))))]:
        reference, release = both(lambda package: model_evaluator(
            package, dataset_evaluation(package, "cv_bench", remasking), tmp_path / "run" / "step1000",
            eval_name=eval_name).get_save_dir(dataset_evaluation(package, "cv_bench", remasking)))
        assert reference == release == expected


def stored_metrics(evaluation):
    """What `ModelEvaluator.run` of the reference writes to `metrics.json`"""
    return dict(
        metrics={"overall": 0.5},
        beaker_experiment_id=None,
        date="12/01/2026, 10:00",
        eval_config=om.to_container(om.create(evaluation)),
        model_config={},
    )


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("remasking", ["top_1", "top_3", "threshold", None])
def test_results_of_the_reference_are_reused(task, remasking, tmp_path, monkeypatch):
    def fail_to_load(self):
        raise AssertionError("The model must not be loaded")

    reference = dataset_evaluation("olmo", task, remasking)
    assert stored_metrics(reference)["eval_config"]["guidance"] is None
    release = dataset_evaluation("fodi", task, remasking)
    evaluator = model_evaluator("fodi", release, tmp_path / "run" / "step1000")
    monkeypatch.setattr(type(evaluator), "initialize_and_load_model", fail_to_load)
    save_dir = Path(evaluator.get_save_dir(release))
    save_dir.mkdir(parents=True)
    (save_dir / "metrics.json").write_text(json.dumps(stored_metrics(reference)))

    assert evaluator.run() == {f"{release.label}/overall": 0.5}
    # and the other way around: what the release writes is what the reference expects
    module("olmo", "eval.model_evaluator").check_cached_metrics(
        stored_metrics(release), reference, "metrics.json")


@pytest.mark.parametrize("changed", [
    dict(max_examples=16), dict(max_new_tokens=12), dict(subset_num_batches=2), dict(remasking="top_2")])
def test_results_of_other_settings_are_refused(changed):
    def error(package, stored_by):
        check = module(package, "eval.model_evaluator").check_cached_metrics
        cached = stored_metrics(dataset_evaluation(stored_by, "blink", **changed))
        with pytest.raises(ValueError, match="other settings") as raised:
            check(cached, dataset_evaluation(package, "blink"), "metrics.json")
        return str(raised.value)

    assert error("olmo", "olmo") == error("fodi", "olmo") == error("fodi", "fodi")


def test_results_of_guided_decoding_are_refused():
    cached = stored_metrics(dataset_evaluation("olmo", "blink"))
    cached["eval_config"]["guidance"] = dict(scale=1.5, mode="drop_image")
    with pytest.raises(ValueError, match="other settings.*guidance"):
        module("fodi", "eval.model_evaluator").check_cached_metrics(
            cached, dataset_evaluation("fodi", "blink"), "metrics.json")


# ---------------------------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------------------------

VOCAB = 23


class TinyModel(nn.Module):
    """The model contract of the trainer and of the optimizer's parameter groups"""

    def __init__(self):
        super().__init__()
        self.wte = nn.Embedding(VOCAB, 16)
        self.vit = nn.Linear(16, 16)
        self.connector = nn.Linear(16, 16)
        self.block = nn.Linear(16, 16)
        self.ff_out = nn.Linear(16, VOCAB, bias=False)

    def forward(self, input_ids, response_mask, response_logits_only):
        hidden = self.block(torch.tanh(self.connector(self.vit(self.wte(input_ids)))))
        if response_logits_only:
            hidden = hidden[response_mask]
        return SimpleNamespace(logits=self.ff_out(hidden), labels=None, loss_masks=None, response_mask=None,
                               metrics=None, internal=None)

    def get_llm_parameters(self):
        return [*self.wte.parameters(), *self.block.parameters(), *self.ff_out.parameters()]

    def get_connector_parameters(self):
        return list(self.connector.parameters())

    def get_vit_parameters(self):
        return list(self.vit.parameters())

    def get_frame_selection_parameters(self):  # the reference optimizer asks for them
        return []

    def get_non_weight_decay_params(self):  # the reference optimizer asks for them
        return []


def tiny_model(llm_only):
    torch.manual_seed(0)
    model = TinyModel()
    if llm_only:
        # launch_scripts/sft.py --llm_only with ft_embedding="lm_head"
        for parameter in [*model.get_connector_parameters(), *model.get_vit_parameters(), model.wte.weight]:
            parameter.requires_grad = False
    return model


def train_config(package, save_folder, max_steps, warmup):
    """The `TrainConfig` of launch_scripts/sft.py, for a run of `max_steps` steps without
    checkpoints"""
    optim, config = module(package, "train.optim"), module(package, "train.trainer_config")
    reference_only, reference_only_optimizer, reference_only_scheduler = {}, {}, {}
    if package == "olmo":
        # What sft.py passes to fields the release dropped
        reference_only = dict(
            fused_loss=False, load_path=None, compile_loss=True, inf_evaluators=[], evaluators=[],
            inf_eval_interval=-1, eval_interval=-1, save_final_unsharded_checkpoint=False)
        reference_only_optimizer = dict(frame_selector_learning_rate=1e-4)
        reference_only_scheduler = dict(frame_selector_t_warmup=warmup)
    return config.TrainConfig(
        run_name="multitask_train",
        save_folder=str(save_folder),
        seed=6198,
        dry_run=False,
        wandb=None,
        compile=None,
        allow_resume=True,
        save_overwrite=True,
        ft_connector=False,
        ft_llm=True,
        ft_vit=False,
        optimizer=optim.OptimizerConfig(
            name=optim.OptimizerType.adamw,
            connector_learning_rate=5e-6,
            vit_learning_rate=5e-6,
            llm_learning_rate=4e-5,
            **reference_only_optimizer,
        ),
        scheduler=optim.SchedulerConfig(
            name=optim.SchedulerType.multimodal,
            connector_t_warmup=warmup,
            vit_t_warmup=warmup,
            llm_t_warmup=warmup,
            alpha_f=0.1,
            warmup_min_lr=0.0,
            **reference_only_scheduler,
        ),
        fsdp=config.FSDPConfig(fsdp2=True),
        save_interval=200,
        save_num_checkpoints_to_keep=0,
        global_train_batch_size=4,
        device_train_microbatch_size=2,
        time_limit=None,
        max_duration=max_steps,
        stop_at=max_steps,
        max_grad_norm=1,
        batch_divisor=config.BatchDivisor.global_batch,
        precision="amp_bf16",
        console_log_interval=1,
        speed_monitor=config.SpeedMonitorConfig(window_size=20),
        softmax_auxiliary_loss=True,
        softmax_auxiliary_loss_scale=1e-4,
        save_final_optim=True,
        response_logits_only=True,
        **reference_only,
    )


def test_the_train_config_keeps_the_values_of_the_reference(tmp_path):
    def settings(package):
        config = train_config(package, tmp_path, max_steps=1000, warmup=100)
        return om.to_container(om.create(config))

    def assert_kept(reference, release, where):
        if isinstance(release, dict):
            for key, value in release.items():
                assert key in reference, f"{where}.{key}"
                assert_kept(reference[key], value, f"{where}.{key}")
        else:
            assert reference == release, where

    reference, release = both(settings)
    for section in ["model", "data"]:  # the other areas' configs
        del release[section]
    assert_kept(reference, release, "config")


def test_a_saved_train_config_loads_for_resuming(tmp_path):
    config_module = module("fodi", "train.trainer_config")
    config = train_config("fodi", tmp_path, max_steps=1000, warmup=100)
    config.model = module("fodi", "models.molmo2.molmo2").Molmo2Config()
    config.data = module("fodi", "data.data_loader").DataLoaderConfig(
        split="train", shuffle=True, drop_last=True, pad="to_max", pin_memory=True, seed=50189)
    config.wandb = config_module.WandbConfig(name="run", project="project", entity="entity", allow_resume=True)
    config.runtime_data = config_module.RuntimeData(
        args="sft.py", hostname="node", date="12/01/2026, 10:00", world_size=4, resuming_from=None,
        wandb_id="abc", wandb_url=None, slurm_job_id="1")
    # What `run_trainer` writes to the save folder and reads back when it resumes
    (tmp_path / "config.yaml").write_text(om.to_yaml(config, resolve=True))

    loaded = config_module.TrainConfig.load(tmp_path / "config.yaml")
    assert om.to_container(om.create(loaded)) == om.to_container(om.create(config))
    assert loaded.runtime_data.wandb_id == "abc"


def build_optimizer(package, config, model):
    if package == "olmo":
        return config.optimizer.build_optimizer(config.max_grad_norm, None, model)
    return config.optimizer.build_optimizer(model)


def train_batches(num_batches):
    generator = torch.Generator().manual_seed(1)
    batches = []
    for _ in range(num_batches):
        input_ids = torch.randint(0, VOCAB, (4, 9), generator=generator)
        loss_masks = torch.rand((4, 9), generator=generator)
        loss_masks[:, :3] = 0  # the prompt
        loss_masks[1, 5] = -1  # a position kept out of the loss
        batches.append(dict(
            input_ids=input_ids,
            labels=torch.randint(0, VOCAB, (4, 9), generator=generator),
            loss_masks=loss_masks,
        ))
    return batches


@pytest.mark.parametrize("llm_only", [True, False])
def test_a_training_run(llm_only, tmp_path, monkeypatch):
    # One process stands for the whole job
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, *args, **kwargs: None)
    max_steps = 12

    def run(package):
        config = train_config(package, tmp_path / package, max_steps, warmup=4)
        model = tiny_model(llm_only)
        optimizer = build_optimizer(package, config, model)
        reference_only = {}
        if package == "olmo":
            reference_only = dict(mesh=None, evaluators=None, inference_evaluators=None)
        logged = []
        with module(package, "train.trainer").Trainer(
            cfg=config, model=model, fsdp_model=model, optim=optimizer, scheduler=config.scheduler.build(),
            train_loader=train_batches(max_steps + 3), device=torch.device("cpu"), checkpointer=None,
            **reference_only,
        ) as trainer:
            # The speed of the device is the only thing a step logs that is not a function of the run
            trainer.log_metrics_to_console = lambda prefix, metrics: logged.append({
                k: float(v) for k, v in metrics.items() if not k.startswith("throughput/device/")})
            trainer.fit()
        counters = (trainer.global_step, trainer.global_train_examples_seen_this_epoch,
                    trainer.global_train_tokens_seen, trainer.cur_train_loss, trainer.min_train_loss)
        groups = [(group["group_name"], group["lr"], group["betas"], group["eps"], group["weight_decay"],
                   len(group["params"])) for group in optimizer.param_groups]
        return logged, counters, groups, model.state_dict(), optimizer.state_dict()["state"]

    reference, release = both(run)
    logged, counters, groups, weights, optimizer_state = release
    assert reference[0] == logged
    assert len(logged) == max_steps and counters[0] == max_steps
    assert reference[1] == counters
    assert reference[2] == groups
    assert [group[0] for group in groups] == (["llm"] if llm_only else ["llm", "connector", "vit"])
    for key, value in reference[3].items():
        assert torch.equal(value, weights[key]), key
    assert reference[4].keys() == optimizer_state.keys()
    for index, state in reference[4].items():
        for key, value in state.items():
            assert torch.equal(torch.as_tensor(value), torch.as_tensor(optimizer_state[index][key])), (index, key)
    # The run is a run: warm-up from 0, then the cosine, and weights that moved
    rates = [step["optim/llm_lr"] for step in logged]
    assert rates[0] == pytest.approx(1e-5) and rates[3] == pytest.approx(4e-5)
    assert rates[-1] == pytest.approx(4e-6)
    assert not torch.equal(weights["ff_out.weight"], tiny_model(llm_only).ff_out.weight)


@pytest.mark.parametrize("group", ["llm", "connector", "vit"])
def test_the_learning_rates_of_the_paper_schedule(group):
    def rates(package):
        scheduler = train_config(package, "unused", max_steps=1000, warmup=100).scheduler.build()
        return [(scheduler.get_lr(4e-5, step, 1000, group), scheduler.get_max_grad_norm(1, step, 1000))
                for step in range(0, 1002)]

    reference, release = both(rates)
    assert reference == release
    assert release[0] == (0, 1)
    assert release[100] == (pytest.approx(4e-5), 1) and release[1000] == (pytest.approx(4e-6), 1)


@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
@pytest.mark.parametrize("compute_z_loss", [True, False])
def test_cross_entropy_loss(reduction, compute_z_loss):
    generator = torch.Generator().manual_seed(2)
    logits = torch.randn((14, VOCAB), generator=generator)
    labels = torch.randint(0, VOCAB, (14,), generator=generator)
    labels[3] = -100

    reference, release = both(lambda package: module(package, "train.trainer").cross_entropy_loss(
        logits, labels, ignore_index=-100, reduction=reduction, compute_z_loss=compute_z_loss, z_loss_scale=1e-4))
    assert torch.equal(reference[0], release[0])
    if compute_z_loss:
        assert torch.equal(reference[1], release[1])
    else:
        assert reference[1] is None and release[1] is None


@pytest.mark.parametrize("response_logits_only", [True, False])
def test_loss_metrics(response_logits_only):
    generator = torch.Generator().manual_seed(3)

    def run(package):
        metrics = module(package, "eval.loss_evaluator").LossMetrics(torch.device("cpu"))
        for _ in range(3):
            batch = dict(labels=torch.randint(0, VOCAB, (2, 7), generator=generator),
                         loss_masks=torch.rand((2, 7), generator=generator) - 0.3)
            logits = torch.randn((2, 7, VOCAB), generator=generator)
            if response_logits_only:
                logits = logits[batch["loss_masks"] > 0]
            output = SimpleNamespace(logits=logits, labels=None, loss_masks=None, metrics=None)
            metrics.update(batch, output, torch.rand((), generator=generator), torch.rand((), generator=generator))
        return metrics.compute()

    generator.manual_seed(3)
    reference = run("olmo")
    generator.manual_seed(3)
    assert reference == run("fodi")
    assert list(reference) == ["CrossEntropyLoss", "ZLoss", "Accuracy"]


# ---------------------------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------------------------

def trained(package, seed):
    """A model after one optimizer step, with the optimizer of a training run"""
    torch.manual_seed(seed)
    model = TinyModel()
    optimizer = build_optimizer(package, train_config(package, "unused", max_steps=4, warmup=2), model)
    generator = torch.Generator().manual_seed(seed)
    output = model(torch.randint(0, VOCAB, (2, 5), generator=generator), None, False)
    output.logits.sum().backward()
    optimizer.step()
    return model, optimizer


@pytest.fixture
def reference_checkpoint(tmp_path):
    """A sharded checkpoint written by the reference, two writer threads as two `.distcp` files"""
    model, optimizer = trained("olmo", seed=0)
    checkpoint = tmp_path / "run" / "step4"
    trainer_state = dict(global_step=4, checkpoints=[str(checkpoint)], global_train_tokens_seen=144)
    module("olmo", "train.checkpointer").Checkpointer(save_thread_count=2).save(
        checkpoint, model, optimizer, trainer_state, config=om.create({"max_duration": 4}))
    return checkpoint, model, optimizer, trainer_state


def assert_same_weights(model, expected):
    for key, value in expected.state_dict().items():
        assert torch.equal(model.state_dict()[key], value), key


def test_a_sharded_checkpoint_of_the_reference_loads(reference_checkpoint):
    checkpoint, model, optimizer, trainer_state = reference_checkpoint
    metadata_file = checkpoint / "model_and_optim" / ".metadata"
    assert b"olmo.train.remote_filesystem" in metadata_file.read_bytes()
    assert len(list((checkpoint / "model_and_optim").glob("*.distcp"))) == 2

    # Resuming: weights, optimizer and trainer state
    fresh, fresh_optimizer = trained("fodi", seed=1)
    checkpointer = module("fodi", "train.checkpointer")
    loaded_state = checkpointer.Checkpointer().load(
        str(checkpoint), fresh, fresh_optimizer, load_optimizer_state=True, load_trainer_state=True)
    assert loaded_state == trainer_state
    assert_same_weights(fresh, model)
    expected, restored = optimizer.state_dict(), fresh_optimizer.state_dict()
    assert expected["param_groups"] == restored["param_groups"]
    for index, state in expected["state"].items():
        for key, value in state.items():
            assert torch.equal(torch.as_tensor(value), torch.as_tensor(restored["state"][index][key])), (index, key)

    # Evaluation and the start of a run: the weights alone
    fresh, _ = trained("fodi", seed=1)
    checkpointer.load_model_state(str(checkpoint), fresh)
    assert_same_weights(fresh, model)

    # The storage entries are the release's class, whatever the file names
    filesystem = module("fodi", "train.remote_filesystem")
    entries = filesystem.RemoteFileSystemReader(str(checkpoint / "model_and_optim")).read_metadata().storage_data
    assert {type(entry) for entry in entries.values()} == {filesystem._StorageInfo}


def test_a_checkpoint_of_the_release_names_its_own_class(tmp_path):
    model, optimizer = trained("fodi", seed=0)
    checkpoint = tmp_path / "run" / "step4"
    module("fodi", "train.checkpointer").Checkpointer().save(checkpoint, model, optimizer, dict(global_step=4))
    metadata = (checkpoint / "model_and_optim" / ".metadata").read_bytes()
    assert b"fodi.train.remote_filesystem" in metadata and b"olmo" not in metadata


def test_a_sharded_checkpoint_of_the_reference_is_compacted(reference_checkpoint):
    checkpoint, model, _, _ = reference_checkpoint
    compact = script("fodi", "scripts/compact_checkpoints.py")
    assert compact.main([str(checkpoint), "--include_latest"]) == 0

    with (checkpoint / "model_and_optim" / ".metadata").open("rb") as f:
        metadata = pickle.load(f)
    assert not any(index.fqn.startswith("optim.") for index in metadata.storage_data)
    assert not (checkpoint / "train").exists()
    fresh, _ = trained("fodi", seed=1)
    module("fodi", "train.checkpointer").load_model_state(str(checkpoint), fresh)
    assert_same_weights(fresh, model)


def test_the_unsharded_loader_is_the_code_of_the_reference():
    # `model.pt` is broadcast from rank 0, which takes a process group: compared as text
    reference, release = both(lambda package: inspect.getsource(
        module(package, "train.checkpointer").load_model_state_unsharded))
    assert reference == release


# ---------------------------------------------------------------------------------------------
# Judges and the table of results
# ---------------------------------------------------------------------------------------------

def judge_reply(messages, caption_qa_prompt):
    """A judge for every protocol, its verdict a function of the request"""
    first, content = messages[0], messages[-1]["content"]
    if first["role"] == "system" and first["content"] == caption_qa_prompt:
        return "AB"[len(content) % 2]
    if first["role"] == "system":  # CAPability
        if "camera angles" in content.split("\n", 1)[0]:
            return json.dumps(dict(pred=["low angle"], reason=""))
        return json.dumps(dict(score=[1, 0, -1][len(content) % 3], reason=""))
    if "score_T1" in content:  # CharXiv descriptive
        return json.dumps(dict(extract_answer_T1="x", score_T1=len(content) % 2))
    return json.dumps(dict(extracted_answer="x", score=len(content) % 2))


def predictions_tree(root):
    """The predictions of the judged tasks as launch_scripts/eval_molmo2.py leaves them next
    to a checkpoint: `predictions.json` rows with the response and the scalar metadata"""
    (root / "step1000").mkdir(parents=True)
    for task, directory in [
        ("charxiv_reasoning", "predictions-ck1000-charxiv_reasoning-validation-top_1"),
        ("charxiv_descriptive", "predictions-ck1000-charxiv_descriptive-validation-top_k"),
        ("caption_qa", "predictions-ck1000-caption_qa-all-top_2"),
        ("capability", "predictions-ck1000-capability-test-top_1"),
        ("capability", "predictions-ck1000-capability_1in5-test-top_1-smoke"),
    ]:
        rows = [dict(prediction=response, prompt="Question?", **metadata)
                for metadata, response in examples(task, blink_names=[])]
        (root / directory).mkdir()
        (root / directory / "predictions.json").write_text(json.dumps(rows))


def test_judges(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "key")
    monkeypatch.setenv("LLM_CACHE_DISABLE", "1")
    monkeypatch.delenv("JUDGE_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    run = tmp_path / "results" / "run"
    predictions_tree(run)
    monkeypatch.setattr(sys, "argv", ["llm_judge_everything.py", str(run / "step1000"), "--concurrency", "1"])

    def judge(package):
        api_utils = module(package, "eval.api_utils")
        api_utils.get_llm_cache.cache_clear()
        api_utils.get_openai_client.cache_clear()
        caption_qa_prompt = module(package, "eval.captionqa_utils").SYSTEM_PROMPT
        requests = []

        def create(**request):
            requests.append(request)
            reply = judge_reply(request["messages"], caption_qa_prompt)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        monkeypatch.setattr(api_utils, "openai", SimpleNamespace(OpenAI=lambda api_key=None: client))
        script(package, "scripts/llm_judge_everything.py").main()
        scores = {}
        for path in sorted(run.glob("*/*_scores.json")):
            scores[str(path.relative_to(run))] = json.loads(path.read_text())
            path.unlink()
        return requests, scores

    (reference_requests, reference), (requests, scores) = both(judge)
    assert reference_requests == requests
    assert reference == scores
    assert list(scores) == [
        "predictions-ck1000-capability-test-top_1/capability_scores.json",
        "predictions-ck1000-capability_1in5-test-top_1-smoke/capability_scores.json",
        "predictions-ck1000-caption_qa-all-top_2/captionqa_scores.json",
        "predictions-ck1000-charxiv_descriptive-validation-top_k/charxiv_scores.json",
        "predictions-ck1000-charxiv_reasoning-validation-top_1/charxiv_scores.json",
    ]
    assert all(file["n_examples"] > 0 and file["average"] for file in scores.values())


def test_compile_metrics(tmp_path):
    results = tmp_path / "results"
    values = (0.1 + 0.01 * i for i in itertools.count())

    def write(run, directory, metrics, score_file=None, average=None):
        path = results / run / directory
        path.mkdir(parents=True)
        (path / "metrics.json").write_text(json.dumps(dict(metrics=metrics, eval_config={})))
        if score_file:
            (path / score_file).write_text(json.dumps(dict(average=average)))

    sweep = ["top_1", "top_2", "top_1-arness"]
    for run, step, tags in [("fodi_4b", 1000, sweep), ("fodi_8b", 500, ["top_1"]), ("fodi_8b", 1000, sweep)]:
        for tag in tags:
            prefix = f"predictions-ck{step}-"
            write(run, f"{prefix}ai2_diagram_v2_mix_transparent-test-{tag}",
                  dict(mc_ai2d_opaque=next(values), mc_ai2d_transparent=next(values)))
            write(run, f"{prefix}real_world_qa_no_instruction-test-{tag}", dict(real_world_qa_score=next(values)))
            write(run, f"{prefix}mmmu_test-validation-{tag}", dict(mmmu_score=next(values)))
            write(run, f"{prefix}blink-validation-{tag}", dict(overall=next(values), accuracy=0.5))
            write(run, f"{prefix}cv_bench-test-{tag}", dict(overall=next(values), accuracy_2d=0.5))
            write(run, f"{prefix}charxiv_descriptive-validation-{tag}", dict(relaxed_correctness=0.5, em=0.25),
                  "charxiv_scores.json", dict(score=100 * next(values)))
            write(run, f"{prefix}charxiv_reasoning-validation-{tag}", dict(relaxed_correctness=0.5, em=0.25),
                  "charxiv_scores.json", dict(score=100 * next(values)))
            write(run, f"{prefix}caption_qa-all-{tag}", {}, "captionqa_scores.json", dict(
                score=100 * next(values), accuracy=50.0, cannot_answer_rate=25.0, macro_score=40.0, natural_score=30.0))
            write(run, f"{prefix}capability-test-{tag}", {}, "capability_scores.json", dict(
                precision=50.0, recall=25.0, hit_rate=75.0, f1=100 * next(values), scene_f1=10.0))
    # the results of a run before the folders carried k, a judge that has not run, a subsample
    write("early", "predictions-ck1000-cv_bench-test-top_k", dict(overall=0.75))
    write("early", "predictions-ck1000-charxiv_reasoning-validation-top_k", dict(relaxed_correctness=0.5))
    write("early", "predictions-ck1000-capability_1in5-test-top_k", {}, "capability_scores.json", dict(f1=12.5))
    # the base checkpoint, whose path has no step
    write("base", "predictions-mmmu_test-validation-top_1", dict(mmmu_score=0.3))

    def table(package):
        compile_metrics = script(package, "scripts/compile_metrics.py")
        rows = compile_metrics.discover([str(results)])
        if package == "olmo":
            return compile_metrics.build_table(rows, False, 1)
        return compile_metrics.build_table(rows, 1)

    reference, (header, body) = both(table)
    assert reference == (header, body)
    assert header[:8] == ["run", "step", "sampling", "ai2d", "rwqa", "mmmu", "charxiv_desc/score", "charxiv_reas/score"]
    assert {column.split("/")[0] for column in header[3:]} == {
        "ai2d", "rwqa", "mmmu", "charxiv_desc", "charxiv_reas", "caption_qa", "cv_bench", "blink", "capability",
        "capability_1in5"}
    assert [row[:3] for row in body] == [
        ["base", "-", "top_1"], ["early", "1000", "top_1"], ["fodi_4b", "1000", "top_1"],
        ["fodi_4b", "1000", "top_1-arness"], ["fodi_4b", "1000", "top_2"], ["fodi_8b", "500", "top_1"],
        ["fodi_8b", "1000", "top_1"], ["fodi_8b", "1000", "top_1-arness"], ["fodi_8b", "1000", "top_2"]]
