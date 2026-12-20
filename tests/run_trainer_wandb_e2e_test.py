"""End-to-end check of `init_wandb_run` with the real wandb SDK and its service process.

A child process starts a fake W&B backend on a localhost port, points the SDK at it and
resumes run `abc`, which the backend reports as logged up to step 1199. Nothing leaves the
machine: the base URL is 127.0.0.1, the API key is a dummy and error reporting is off.

The fake speaks the slice of W&B's GraphQL and file-stream protocol that wandb 0.27 uses to
start a run, so an SDK upgrade may need it adjusted. The tests skip themselves where a
localhost port cannot be bound (sandboxes). `run_trainer_wandb_test.py` covers the same logic
without the SDK.
"""
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
RUN_ID = "abc"
CHECKPOINT_STEP = 1000
LAST_LOGGED_STEP = 1199


def _can_bind_localhost() -> bool:
    try:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
        return True
    except OSError:
        return False


pytestmark = pytest.mark.skipif(
    not _can_bind_localhost(), reason="cannot bind a localhost port for the fake W&B backend")


class FakeBackend(BaseHTTPRequestHandler):
    """A W&B server holding run `abc` with 1200 history rows."""
    operations = []
    uploaded_steps = []
    lock = threading.Lock()

    def log_message(self, *args):
        pass

    def _send(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        return self.rfile.read(int(self.headers.get("Content-Length") or 0))

    def do_GET(self):
        self._send(200, {})

    def do_PUT(self):
        self._body()
        self._send(200, {})

    def do_POST(self):
        raw = self._body()
        if self.path.startswith("/graphql"):
            self._graphql(json.loads(raw))
            return
        # The file stream: history rows arrive as JSON lines
        history = json.loads(raw).get("files", {}).get("wandb-history.jsonl")
        if history:
            with self.lock:
                self.uploaded_steps.extend(json.loads(row)["_step"] for row in history["content"])
        self._send(200, {})

    def _graphql(self, request):
        query = request.get("query", "")
        variables = request.get("variables") or {}
        name = re.search(r"(?:query|mutation)\s+(\w+)", query)
        with self.lock:
            self.operations.append(name.group(1) if name else "?")
        entity = {"id": "RW50", "name": "ent"}
        project = {"id": "UHJv", "name": "proj", "entity": entity}
        if "RunResumeStatus" in query:
            last_row = {"_step": LAST_LOGGED_STEP, "_runtime": 100, "_timestamp": 1790000000}
            self._send(200, {"data": {"model": {
                "id": "UHJv", "name": "proj", "entity": entity,
                "bucket": {
                    "id": "QnVj", "name": RUN_ID, "displayName": "n", "tags": ["t"], "notes": None,
                    "summaryMetrics": json.dumps(dict(last_row, x=0.5)),
                    "config": json.dumps({"a": {"value": 1}, "_wandb": {"value": {}}}),
                    "wandbConfig": json.dumps({"t": {}}),
                    "logLineCount": 10,
                    "historyLineCount": LAST_LOGGED_STEP + 1,
                    "eventsLineCount": 5,
                    "historyTail": json.dumps([json.dumps(dict(last_row, x=0.5))]),
                    "eventsTail": json.dumps([json.dumps({"_runtime": 100, "system.cpu": 1.0})]),
                },
            }}})
        elif "upsertBucket" in query:
            self._send(200, {"data": {"upsertBucket": {
                "bucket": {
                    "id": "QnVj", "name": RUN_ID, "displayName": "n", "description": None,
                    "config": "{}", "sweepName": None, "project": project,
                    "historyLineCount": LAST_LOGGED_STEP + 1,
                },
                "inserted": False,
            }}})
        elif "createRunFiles" in query:
            host = self.headers.get("Host")
            self._send(200, {"data": {"createRunFiles": {
                "runID": "QnVj", "uploadHeaders": [],
                "files": [{"name": f, "uploadUrl": f"http://{host}/upload/{f}"}
                          for f in variables.get("files") or []],
            }}})
        elif "serverInfo" in query:
            self._send(200, {"data": {"serverInfo": {"features": [], "cliVersionInfo": None}}})
        else:
            self._send(200, {"data": {}})


def _child_main() -> None:
    """Resume the run through `init_wandb_run`, log below and above the run's last step"""
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeBackend)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    tmp = tempfile.mkdtemp(prefix="wandb_e2e_")
    for var in [v for v in os.environ if v.startswith("WANDB_")]:
        del os.environ[var]
    os.environ.update({
        "WANDB_BASE_URL": f"http://127.0.0.1:{server.server_address[1]}",
        "WANDB_API_KEY": "0" * 40,
        "WANDB_CONFIG_DIR": os.path.join(tmp, "config"),
        "WANDB_CACHE_DIR": os.path.join(tmp, "cache"),
        "WANDB_DATA_DIR": os.path.join(tmp, "data"),
        "WANDB_ERROR_REPORTING": "false",
        "WANDB_DISABLE_GIT": "true",
        "WANDB_CONSOLE": "off",
        "WANDB_SILENT": "true",
    })
    # `fodi` has to come from this checkout, not from an editable install of another one
    sys.path.insert(0, str(REPO_ROOT))
    result = dict(error=None, resumed=None, starting_step=None)
    try:
        import wandb
        from fodi.train.run_trainer import init_wandb_run
        from fodi.train.trainer_config import WandbConfig

        cfg = WandbConfig(project="proj", entity="ent", group="g", name="n", tags=["t"])
        init_wandb_run(cfg, wandb_dir=tmp, config={"a": 1}, resume_run_id=RUN_ID)
        result.update(resumed=wandb.run.resumed, starting_step=wandb.run.starting_step)
        wandb.log({"x": 1.0}, step=CHECKPOINT_STEP)
        wandb.log({"x": 2.0}, step=LAST_LOGGED_STEP + 101)
        wandb.finish()
    except BaseException as e:  # noqa: the parent reports whatever went wrong
        result["error"] = f"{type(e).__module__}.{type(e).__name__}: {e}"
    with FakeBackend.lock:
        result.update(operations=list(FakeBackend.operations),
                      uploaded_steps=list(FakeBackend.uploaded_steps))
    print("RESULT " + json.dumps(result), flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    os._exit(0)  # skip wandb's exit hooks, the run is finished or broken either way


def _resume() -> dict:
    proc = subprocess.run(
        [sys.executable, __file__],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=600,
    )
    results = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert results, f"no result from the child\nstdout: {proc.stdout[-2000:]}\nstderr: {proc.stderr[-2000:]}"
    return json.loads(results[-1][len("RESULT "):])


def test_resume():
    result = _resume()
    assert result["error"] is None
    assert result["resumed"] is True
    assert result["starting_step"] == LAST_LOGGED_STEP + 1
    # The row logged at the checkpoint step is below the run's last step and is dropped
    assert result["uploaded_steps"] == [LAST_LOGGED_STEP + 101]
    assert "RunResumeStatus" in result["operations"]


if __name__ == "__main__":
    _child_main()
