"""W&B run setup in fodi/train/run_trainer.py: `init_wandb_run` starts a run or resumes one
under its id; `slurm_job_info` supplies the SLURM job ids stamped into the run config and
`RuntimeData`. `run_trainer_wandb_e2e_test.py` runs the resume through the real SDK."""
import pytest

from fodi.train import run_trainer
from fodi.train.run_trainer import init_wandb_run, slurm_job_info
from fodi.train.trainer_config import RuntimeData, WandbConfig


class FakeWandb:
    """Stands in for `wandb.init`, recording its arguments"""

    def __init__(self):
        self.calls = []

    def init(self, **kwargs):
        self.calls.append(kwargs)
        return "run"


@pytest.fixture
def fake_wandb(monkeypatch):
    fake = FakeWandb()
    monkeypatch.setattr(run_trainer.wandb, "init", fake.init)
    return fake


def _cfg(**kw):
    return WandbConfig(project="proj", entity="ent", group="g", name="n", tags=["t"], **kw)


def test_new_run(fake_wandb):
    init_wandb_run(_cfg(), wandb_dir="d", config={"a": 1})
    (call,) = fake_wandb.calls
    assert "id" not in call and "resume" not in call and "resume_from" not in call
    assert call["project"] == "proj" and call["config"] == {"a": 1} and call["dir"] == "d"


def test_resume(fake_wandb):
    init_wandb_run(_cfg(), wandb_dir="d", config={}, resume_run_id="abc")
    (call,) = fake_wandb.calls
    assert call["id"] == "abc" and call["resume"] == "allow" and "resume_from" not in call


SLURM_VARS = ["SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID"]


@pytest.fixture
def no_slurm(monkeypatch):
    for var in SLURM_VARS:
        monkeypatch.delenv(var, raising=False)


def test_slurm_job_info_outside_slurm(no_slurm):
    assert slurm_job_info() == {}


def test_slurm_job_info_records_the_job_id(no_slurm, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "123456")
    assert slurm_job_info() == {"slurm_job_id": "123456"}


def test_slurm_job_info_records_array_ids(no_slurm, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "123458")
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "123456")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "2")
    assert slurm_job_info() == {
        "slurm_job_id": "123458",
        "slurm_array_job_id": "123456",
        "slurm_array_task_id": "2",
    }


def test_slurm_job_info_ignores_empty_values(no_slurm, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "")
    assert slurm_job_info() == {}


def test_runtime_data_defaults_slurm_job_id():
    """Saved configs from before the field existed still load."""
    data = RuntimeData(
        args="", hostname="h", date="d", world_size=1, resuming_from=None,
        wandb_id=None, wandb_url=None,
    )
    assert data.slurm_job_id is None
