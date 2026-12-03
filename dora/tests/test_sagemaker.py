# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from io import StringIO
import os
from pathlib import Path
import re
import stat
from types import SimpleNamespace

import pytest

from ..sagemaker import (
    CLOUDWATCH_INITIAL_LOG_LINES,
    SagemakerExecutor,
    SagemakerJob,
    SagemakerWatcher,
    _call_aws_with_retry,
    _clean_log_text,
    _lock_training_log,
    _stream_cloudwatch_training_job_logs,
    ensure_background_log_stream,
    training_job_log_path,
)


@pytest.fixture(autouse=True)
def isolated_job_watcher(monkeypatch):
    monkeypatch.setattr(SagemakerJob, "watcher", SagemakerWatcher())


class _DummyMain:
    def get_xp(self, argv):
        return SimpleNamespace(sig="abc123")


class _DummyTrainingJob:
    name = "real-job-id"


class _DummyEstimator:
    latest = None

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.latest_training_job = _DummyTrainingJob()
        type(self).latest = self

    def fit(self, inputs=None, wait=False, job_name=None):
        self.fit_inputs = inputs
        self.fit_wait = wait
        self.fit_job_name = job_name


def test_sagemaker_submit_uses_final_job_name_for_logs(tmpdir, monkeypatch):
    monkeypatch.setattr("dora.sagemaker._make_estimator", _DummyEstimator)

    folder = Path(tmpdir) / "submitit"
    executor = SagemakerExecutor(
        folder=folder,
        sagemaker={"output_path": "s3://bucket/root/"},
        instance_type="ml.g5",
        max_run=123,
    )

    job = executor.submit(None, _DummyMain(), ["--flag"], requeue=True)

    assert job.job_id == "real-job-id"
    assert _DummyEstimator.latest.fit_inputs is None
    assert training_job_log_path(folder, "real-job-id").exists()


def test_sagemaker_submit_passes_configured_inputs(tmpdir, monkeypatch):
    monkeypatch.setattr("dora.sagemaker._make_estimator", _DummyEstimator)
    monkeypatch.setattr("dora.sagemaker._make_training_input", lambda **kwargs: kwargs)

    executor = SagemakerExecutor(
        folder=Path(tmpdir) / "submitit",
        sagemaker={"output_path": "s3://bucket/root/"},
        inputs={
            "manifests": {"s3_data": "s3://bucket/manifests/", "input_mode": "File"},
            "unused": {"s3_data": None},
        },
        instance_type="ml.g5",
        max_run=123,
    )

    job = executor.submit(None, _DummyMain(), ["--flag"], requeue=True)

    assert job.job_id == "real-job-id"
    assert _DummyEstimator.latest.fit_inputs == {
        "manifests": {"s3_data": "s3://bucket/manifests/", "input_mode": "File"}
    }


@pytest.mark.parametrize("git_save", [False, True])
def test_sagemaker_submit_bundles_entrypoint_and_hydra_configs(tmp_path, monkeypatch, git_save):
    original_project = tmp_path / "project"
    project = tmp_path / "clone" if git_save else original_project
    configs = project / "configs"
    (configs / "data").mkdir(parents=True)
    (configs / "data" / "new_dataset.yaml").write_text("train_sources: []\n")
    (project / "src").mkdir()
    (project / "src" / "train.py").write_text("print('train')\n")
    (project / "src" / "cache").mkdir()
    (project / "src" / "cache" / "embeddings.parquet").write_text("runtime cache\n")
    (project / "src" / "eval_outputs").mkdir()
    (project / "src" / "eval_outputs" / "scores.json").write_text("{}\n")
    (project / "requirements.txt").write_text("dora-search\n")
    if git_save:
        monkeypatch.setenv("_DORA_ORIGINAL_DIR", str(original_project))
        monkeypatch.chdir(project)

    class _InspectingEstimator(_DummyEstimator):
        def fit(self, inputs=None, wait=False, job_name=None):
            source_dir = Path(self.kwargs["source_dir"])
            self.source_files = sorted(
                path.relative_to(source_dir).as_posix()
                for path in source_dir.rglob("*")
                if path.is_file()
            )
            super().fit(inputs=inputs, wait=wait, job_name=job_name)

    monkeypatch.setattr("dora.sagemaker._make_estimator", _InspectingEstimator)
    main = _DummyMain()
    main.full_config_path = original_project / "configs"
    executor = SagemakerExecutor(
        folder=tmp_path / "submitit",
        sagemaker={
            "output_path": "s3://bucket/root/",
            "entry_point": "src/train.py",
            "source_dir": None,
        },
        instance_type="ml.g5",
        max_run=123,
    )

    executor.submit(None, main, ["data=new_dataset"], requeue=True)

    assert _InspectingEstimator.latest.source_files == [
        "configs/data/new_dataset.yaml",
        "requirements.txt",
        "src/train.py",
    ]
    assert not Path(_InspectingEstimator.latest.kwargs["source_dir"]).exists()


def test_sagemaker_submit_drops_training_plan_for_instance_override(tmpdir, monkeypatch):
    monkeypatch.setattr("dora.sagemaker._make_estimator", _DummyEstimator)

    executor = SagemakerExecutor(
        folder=Path(tmpdir) / "submitit",
        sagemaker={
            "output_path": "s3://bucket/root/",
            "instance_type": "ml.p5.4xlarge",
            "training_plan": "arn:aws:sagemaker:region:account:training-plan/example",
        },
        instance_type="ml.g6e.2xlarge",
        max_run=123,
    )

    executor.submit(None, _DummyMain(), ["--flag"], requeue=True)

    assert _DummyEstimator.latest.kwargs["instance_type"] == "ml.g6e.2xlarge"
    assert "training_plan" not in _DummyEstimator.latest.kwargs


def test_sagemaker_submit_preserves_explicit_estimator_config(tmp_path, monkeypatch):
    monkeypatch.setattr("dora.sagemaker._make_estimator", _DummyEstimator)
    estimator_cfg = {
        "base_job_name": "project/A_" * 10,
        "output_path": "s3://bucket/root",
        "checkpoint_s3_uri": "s3://bucket/checkpoints",
        "entry_point": "train.py",
        "source_dir": "s3://bucket/source.tar.gz",
        "instance_type": "ml.g5.2xlarge",
        "max_run": 120,
        "container_arguments": ["--config"],
        "environment": {"TRAINING_MODE": "production"},
    }
    executor = SagemakerExecutor(folder=tmp_path, sagemaker=estimator_cfg)

    executor.submit(None, _DummyMain(), ["--flag"])
    first_submission = _DummyEstimator.latest
    executor.submit(None, _DummyMain(), ["--flag"])

    assert first_submission.kwargs == {
        **estimator_cfg,
        "output_path": "s3://bucket/root/abc123",
        "container_arguments": ["--config", "--flag"],
    }
    first_job_name = first_submission.fit_job_name
    assert len(first_job_name) <= 63
    assert re.fullmatch(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", first_job_name)
    assert first_job_name != _DummyEstimator.latest.fit_job_name


def test_sagemaker_submit_requires_source_dir_without_hydra(tmp_path):
    executor = SagemakerExecutor(folder=tmp_path, sagemaker={"entry_point": "train.py"})

    with pytest.raises(ValueError, match="SageMaker source_dir"):
        executor.submit(None, _DummyMain(), [])


def test_sagemaker_watcher_refreshes_and_cancels(monkeypatch):
    class _Client:
        status = "InProgress"

        def describe_training_job(self, TrainingJobName):
            assert TrainingJobName == "job"
            return {"TrainingJobStatus": self.status}

        def stop_training_job(self, TrainingJobName):
            assert TrainingJobName == "job"
            self.status = "Stopping"

    client = _Client()
    monkeypatch.setattr(SagemakerWatcher, "client", client)
    job = SagemakerJob("job")

    assert job.state == "SUBMITTED"
    assert job.watcher.get_state("job", mode="force") == "RUNNING"
    job.cancel()
    assert job.state == "STOPPING"
    assert not job.watcher.is_done("job", mode="force")
    client.status = "Stopped"
    assert job.watcher.is_done("job", mode="force")
    assert job.state == "CANCELLED"


def test_ensure_background_log_stream_reuses_existing_streamer(tmp_path, monkeypatch):
    log_path = tmp_path / "job_0_log.out"

    def _unexpected_popen(*args, **kwargs):
        raise AssertionError("background streamer should not be started twice")

    monkeypatch.setattr("dora.sagemaker.sp.Popen", _unexpected_popen)

    with _lock_training_log(log_path):
        assert not ensure_background_log_stream("job", log_path)


def test_ensure_background_log_stream_transfers_lock(tmp_path, monkeypatch):
    log_path = tmp_path / "job_0_log.out"
    lock_fds = []

    def _popen(*args, pass_fds, **kwargs):
        lock_fds.append(os.dup(pass_fds[0]))

    monkeypatch.setattr("dora.sagemaker.sp.Popen", _popen)

    previous_umask = os.umask(0)
    try:
        assert ensure_background_log_stream("job", log_path)
        assert not ensure_background_log_stream("job", log_path)
    finally:
        os.umask(previous_umask)
        for fd in lock_fds:
            os.close(fd)

    assert stat.S_IMODE(log_path.stat().st_mode) == 0o600
    lock_path = log_path.with_suffix(".cloudwatch.lock")
    assert stat.S_IMODE(lock_path.stat().st_mode) == 0o600


@pytest.mark.parametrize("destination", ["log", "lock"])
def test_ensure_background_log_stream_refuses_symlinks(tmp_path, monkeypatch, destination):
    log_path = tmp_path / "job_0_log.out"
    target = tmp_path / "existing-file"
    target.write_text("unchanged")
    symlink = log_path if destination == "log" else log_path.with_suffix(".cloudwatch.lock")
    symlink.symlink_to(target)

    def _unexpected_popen(*args, **kwargs):
        raise AssertionError("a symlink should not be used by the background streamer")

    monkeypatch.setattr("dora.sagemaker.sp.Popen", _unexpected_popen)

    with pytest.raises(OSError):
        ensure_background_log_stream("job", log_path)

    assert target.read_text() == "unchanged"


def test_cloudwatch_log_removes_terminal_control_characters():
    message = "\x1b[32métape\t1\x00\x07#015#033[0m完了\u009b\x7f\r\nfin\x1b"

    assert _clean_log_text(message) == "étape\t1\n完了\nfin"


class _FakeAwsError(Exception):
    def __init__(self, code, status):
        self.response = {
            "Error": {"Code": code},
            "ResponseMetadata": {"HTTPStatusCode": status},
        }


def test_cloudwatch_408_is_retried():
    calls = []
    sleeps = []

    def _operation():
        calls.append(None)
        if len(calls) < 3:
            raise _FakeAwsError("408", 408)
        return "ok"

    result = _call_aws_with_retry(_operation, retry_forever=False, sleep=sleeps.append)

    assert result == "ok"
    assert len(calls) == 3
    assert sleeps == [1, 2]


def test_cloudwatch_initial_history_is_limited_to_500_lines():
    class _LogsClient:
        def describe_log_streams(self, **kwargs):
            return {
                "logStreams": [
                    {"logStreamName": "job/algo-1"},
                    {"logStreamName": "job/algo-2"},
                ]
            }

        def get_log_events(self, **kwargs):
            offset = 0 if kwargs["logStreamName"].endswith("1") else 350
            return {
                "events": [
                    {"timestamp": index, "message": f"line {index}"}
                    for index in range(offset, offset + 350)
                ],
                "nextForwardToken": kwargs["logStreamName"] + "-end",
            }

    output = StringIO()
    _stream_cloudwatch_training_job_logs(
        "job", output, _LogsClient(), None, wait=False, sleep=lambda _: None
    )

    lines = output.getvalue().splitlines()
    assert len(lines) == CLOUDWATCH_INITIAL_LOG_LINES
    assert lines[0] == "line 200"
    assert lines[-1] == "line 699"


def test_cloudwatch_stream_continues_from_forward_token():
    class _LogsClient:
        def __init__(self):
            self.requests = []

        def describe_log_streams(self, **kwargs):
            return {"logStreams": [{"logStreamName": "job/algo-1"}]}

        def get_log_events(self, **kwargs):
            self.requests.append(kwargs)
            token = kwargs.get("nextToken")
            if token is None:
                events = [{"timestamp": 1, "message": "recent"}]
                next_token = "after-recent"
            elif token == "after-recent":
                events = [{"timestamp": 2, "message": "live"}]
                next_token = "after-live"
            else:
                events = []
                next_token = "after-live"
            return {"events": events, "nextForwardToken": next_token}

    class _SagemakerClient:
        def describe_training_job(self, **kwargs):
            return {"TrainingJobStatus": "Completed"}

    logs_client = _LogsClient()
    output = StringIO()
    _stream_cloudwatch_training_job_logs(
        "job",
        output,
        logs_client,
        _SagemakerClient(),
        wait=True,
        poll=0,
        sleep=lambda _: None,
    )

    assert output.getvalue().splitlines() == ["recent", "live"]
    assert logs_client.requests[1]["nextToken"] == "after-recent"
    assert logs_client.requests[2]["nextToken"] == "after-live"
