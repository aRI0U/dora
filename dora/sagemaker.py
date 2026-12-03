# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Submit training jobs to SageMaker and read their CloudWatch logs."""

from contextlib import contextmanager, ExitStack
from datetime import datetime
from pathlib import Path
import os
import re
import shutil
import stat
import subprocess as sp
import sys
import tempfile
import time
import typing as tp
from uuid import uuid4

_ANSI_RE = re.compile(r"(?:\x1b|\033)\[[0-?]*[ -/]*[@-~]")
_HASH_ANSI_RE = re.compile(r"#033\[[0-9;?]*[ -/]*[@-~]")
_LOG_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
_TRAINING_LOG_GROUP = "/aws/sagemaker/TrainingJobs"
_TERMINAL_TRAINING_STATES = {"Completed", "Failed", "Stopped"}
_TRANSIENT_AWS_ERROR_CODES = {
    "408",
    "429",
    "InternalFailure",
    "InternalServerError",
    "PriorRequestNotComplete",
    "RequestLimitExceeded",
    "RequestTimeout",
    "RequestTimeoutException",
    "ServiceUnavailable",
    "ServiceUnavailableException",
    "SlowDown",
    "Throttling",
    "ThrottlingException",
    "TooManyRequestsException",
}

# Keep this in sync with the number of lines shown by `dora launch` and
# `dora info`. CloudWatch calls this a limit on events; the final rendering is
# capped again by line count in case an event contains embedded newlines.
CLOUDWATCH_INITIAL_LOG_LINES = 500
_INSTALL_SAGEMAKER = "From the Dora checkout, run pip install '.[sagemaker]'"
_CloudWatchEvent = tp.Dict[str, tp.Any]


def _make_estimator(**kwargs):
    try:
        from sagemaker.estimator import Estimator
    except ImportError as error:
        raise ImportError(_INSTALL_SAGEMAKER) from error
    return Estimator(**kwargs)


def _make_training_input(**kwargs):
    try:
        from sagemaker.inputs import TrainingInput
    except ImportError as error:
        raise ImportError(_INSTALL_SAGEMAKER) from error
    return TrainingInput(**kwargs)


def _training_inputs(inputs_cfg: tp.Optional[tp.Mapping[str, tp.Mapping[str, tp.Any]]]):
    if not inputs_cfg:
        return None
    inputs = {}
    for channel, config in inputs_cfg.items():
        s3_data = config.get("s3_data") if config else None
        if not s3_data:
            continue
        inputs[channel] = _make_training_input(**config)
    return inputs or None


def _copy_source(source: Path, destination: Path) -> None:
    """Copy a training source file/tree while excluding local cache state."""
    ignore_patterns = shutil.ignore_patterns(
        "__pycache__",
        "*.pyc",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".git",
        ".env",
        ".env.*",
        ".aws",
        ".venv",
        # Runtime artifacts can be many gigabytes and are never part of the
        # SageMaker training source.  Copying them also multiplies disk usage
        # when Dora submits several jobs concurrently.
        "cache",
        "checkpoints",
        "eval_outputs",
        "eval_state",
        "logs",
        "outputs",
        "results",
        "temp",
    )
    def ignore(directory, names):
        ignored = ignore_patterns(directory, names)
        return ignored | {name for name in names if (Path(directory) / name).is_symlink()}

    if source.is_symlink():
        return
    if source.is_dir():
        shutil.copytree(source, destination, ignore=ignore)
    elif source.is_file():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


@contextmanager
def _prepare_source_bundle(main, entry_point: str):
    """Build the source tree expected by a Hydra training entry point.

    SageMaker otherwise uploads only ``entry_point`` when Dora creates the
    estimator directly. That silently falls back to code/configs baked into the
    image and breaks newly added Hydra config groups.
    """
    config_path = getattr(main, "full_config_path", None)
    if config_path is None:
        raise ValueError(
            "Set SageMaker source_dir when the training main has no Hydra config path."
        )
    config_dir = Path(config_path).resolve()
    original_dir = os.environ.get("_DORA_ORIGINAL_DIR")
    if original_dir is not None:
        config_dir = (Path.cwd() / os.path.relpath(config_dir, original_dir)).resolve()
    if not config_dir.is_dir():
        raise ValueError(
            f"Hydra config directory {config_dir} does not exist. Set SageMaker source_dir."
        )

    project_root = config_dir.parent
    entry_path = Path(entry_point)
    entry_source = project_root / entry_path
    if entry_path.is_absolute() or ".." in entry_path.parts or not entry_source.is_file():
        raise ValueError(
            f"SageMaker entry_point must be a file relative to {project_root} "
            "for automatic source packaging. Set SageMaker source_dir for a different layout."
        )
    top_level_source = project_root / entry_path.parts[0]
    with tempfile.TemporaryDirectory(prefix="dora-sagemaker-src-") as source_dir:
        bundle_root = Path(source_dir)
        _copy_source(top_level_source, bundle_root / top_level_source.name)
        if not (bundle_root / entry_path).is_file():
            raise ValueError(f"Cannot bundle {entry_point}. Set SageMaker source_dir explicitly.")

        for source in (config_dir, project_root / "manifests", project_root / "pyproject.toml",
                       project_root / "requirements.txt"):
            if source != top_level_source:
                _copy_source(source, bundle_root / source.name)
        yield source_dir


class SagemakerWatcher:
    client = None

    def __init__(self) -> None:
        self.jobs: tp.Dict[str, str] = {}

    def update(self):
        for job_id in list(self.jobs):
            self.get_state(job_id, mode="force")

    @classmethod
    def _get_client(cls):
        if cls.client is None:
            try:
                import boto3  # type: ignore[import-untyped]
            except ImportError as error:
                raise ImportError(_INSTALL_SAGEMAKER) from error
            cls.client = boto3.client("sagemaker")
        return cls.client

    def get_state(self, job_id: str, mode: str = "standard") -> str:
        state = self.jobs.get(job_id)
        if mode == "force" or state is None or state == "UNKNOWN":
            state = self._describe(self._get_client(), job_id)
            self.jobs[job_id] = state
        return state

    def is_done(self, job_id: str, mode: str = "standard") -> bool:
        return self.get_state(job_id, mode) in {"COMPLETED", "FAILED", "CANCELLED"}

    @staticmethod
    def _map_state(status: str) -> str:
        mapping = {
            "Completed": "COMPLETED",
            "Failed": "FAILED",
            "Stopped": "CANCELLED",
            "InProgress": "RUNNING",
        }
        return mapping.get(status, status.upper())

    def _describe(self, client, job_id: str) -> str:
        try:
            desc = client.describe_training_job(TrainingJobName=job_id)
        except Exception as error:
            if not _is_transient_aws_error(error):
                raise
            return "UNKNOWN"
        return self._map_state(desc.get("TrainingJobStatus", "UNKNOWN"))


class SagemakerJob:
    watcher = SagemakerWatcher()

    def __init__(self, job_id: str):
        self.job_id = job_id
        self.watcher.jobs[job_id] = "SUBMITTED"

    def cancel(self):
        self.watcher._get_client().stop_training_job(TrainingJobName=self.job_id)
        self.watcher.jobs[self.job_id] = "STOPPING"

    @property
    def state(self):
        return self.watcher.get_state(self.job_id)


def _training_job_name(base_name: str, signature: str) -> str:
    prefix = re.sub(r"[^A-Za-z0-9-]+", "-", base_name).strip("-") or "dora"
    suffix = f"-{signature}-{uuid4().hex[:16]}"
    return prefix[:63 - len(suffix)].rstrip("-") + suffix


class SagemakerExecutor:
    job_class = SagemakerJob

    def __init__(
        self,
        folder: tp.Union[Path, str],
        **parameters,
    ) -> None:
        self.folder = Path(folder).absolute()
        self.parameters = dict(parameters)

    def update_parameters(self, **kwargs):
        self.parameters.update(kwargs)

    def submit(self, tgt, main, argv: tp.Sequence[str], requeue: bool = True) -> SagemakerJob:
        estimator_cfg = dict(self.parameters["sagemaker"])
        instance_type = self.parameters.get("instance_type")
        if instance_type is not None:
            if instance_type != estimator_cfg.get("instance_type"):
                estimator_cfg.pop("training_plan", None)
            estimator_cfg["instance_type"] = instance_type
        max_run = self.parameters.get("max_run")
        if max_run is not None:
            estimator_cfg["max_run"] = max_run
        tags = estimator_cfg.get("tags")
        if isinstance(tags, dict):
            estimator_cfg["tags"] = [{"Key": key, "Value": value} for key, value in tags.items()]

        xp = main.get_xp(argv)
        job_id = _training_job_name(estimator_cfg.get("base_job_name") or "dora", xp.sig)
        output_path = estimator_cfg.get("output_path")
        if output_path:
            output_path = f"{output_path.rstrip('/')}/{xp.sig}"
            estimator_cfg["output_path"] = output_path
            estimator_cfg.setdefault("checkpoint_s3_uri", output_path + "/checkpoints")
        configured_args = estimator_cfg.get("container_arguments") or []
        if configured_args or argv:
            estimator_cfg["container_arguments"] = [*configured_args, *argv]

        with ExitStack() as stack:
            entry_point = estimator_cfg.get("entry_point")
            explicit_source = estimator_cfg.get("source_dir") or estimator_cfg.get("git_config")
            if entry_point and not explicit_source:
                source_bundle = _prepare_source_bundle(main, entry_point)
                estimator_cfg["source_dir"] = stack.enter_context(source_bundle)
            estimator = _make_estimator(**estimator_cfg)
            estimator.fit(
                inputs=_training_inputs(self.parameters.get("inputs")),
                wait=False,
                job_name=job_id,
            )

        training_job = getattr(estimator, "latest_training_job", None)
        if training_job is not None and getattr(training_job, "name", None):
            job_id = training_job.name

        log_path = training_job_log_path(self.folder, job_id)
        _ensure_log_file(log_path)
        _append_log_header(log_path, f"Scheduled SageMaker training job {job_id}.")
        return SagemakerJob(job_id)

    @contextmanager
    def batch(self):
        yield


def _clean_log_text(text: str) -> str:
    text = text.replace("#015", "\r")
    text = _HASH_ANSI_RE.sub("", text)
    text = _ANSI_RE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return _LOG_CONTROL_RE.sub("", text)


def training_job_log_path(folder: tp.Union[Path, str], job_id: str) -> Path:
    return Path(folder) / f"{job_id}_0_log.out"


@contextmanager
def _open_for_append(path: Path):
    flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(path, flags, 0o600), "a", encoding="utf-8") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError(f"Expected a regular log file at {path}.")
        yield stream


@contextmanager
def _lock_training_log(log_path: Path):
    import fcntl

    with _open_for_append(log_path.with_suffix(".cloudwatch.lock")) as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield None
        else:
            yield lock


def ensure_logs_synced(job_id: str, log_path: tp.Union[Path, str], wait: bool = False):
    log_path = Path(log_path)
    _ensure_log_file(log_path)
    with _lock_training_log(log_path) as lock:
        if lock is not None:
            _stream_training_job_logs(job_id, str(log_path), wait=wait)


def ensure_background_log_stream(job_id: str, log_path: tp.Union[Path, str]) -> bool:
    log_path = Path(log_path)
    _ensure_log_file(log_path)
    cmd = [
        sys.executable,
        "-c",
        (
            "from dora.sagemaker import _stream_training_job_logs; "
            f"_stream_training_job_logs({job_id!r}, {str(log_path)!r})"
        ),
    ]
    with _lock_training_log(log_path) as lock:
        if lock is None:
            return False
        with _open_for_append(log_path) as stream:
            # The child retains the lock until it is finished writing logs.
            sp.Popen(
                cmd,
                stdout=stream,
                stderr=stream,
                stdin=sp.DEVNULL,
                start_new_session=True,
                pass_fds=(lock.fileno(),),
            )
    return True


def _ensure_log_file(log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with _open_for_append(log_path):
        pass


def _append_log_header(log_path: Path, message: str):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _open_for_append(log_path) as stream:
        stream.write(f"[{timestamp}] {message}\n")


def _stream_training_job_logs(job_id: str, log_path: str, wait: bool = True):
    try:
        import boto3
        from botocore.config import Config  # type: ignore[import-untyped]
    except ImportError as error:
        raise ImportError(_INSTALL_SAGEMAKER) from error

    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    retry_config = Config(retries={"mode": "standard", "max_attempts": 15})
    boto_session = boto3.Session()
    logs_client = boto_session.client("logs", config=retry_config)
    sagemaker_client = boto_session.client("sagemaker", config=retry_config)

    with _open_for_append(path) as stream:
        try:
            _stream_cloudwatch_training_job_logs(
                job_id,
                stream,
                logs_client,
                sagemaker_client,
                wait=wait,
            )
        except Exception as error:
            # A foreground, one-shot sync should not make the whole Dora command
            # fail merely because CloudWatch stayed unavailable for a few retries.
            # The background streamer retries transient failures indefinitely.
            if wait or not _is_transient_aws_error(error):
                raise
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            stream.write(
                f"[{timestamp}] CloudWatch logs are temporarily unavailable; "
                "will retry on the next Dora command.\n"
            )
            stream.flush()


def _stream_cloudwatch_training_job_logs(
    job_id: str,
    stream,
    logs_client,
    sagemaker_client,
    wait: bool = True,
    poll: float = 5,
    sleep: tp.Callable[[float], None] = time.sleep,
):
    """Write recent CloudWatch history, then follow only newly arriving events."""
    positions: tp.Dict[str, str] = {}

    stream_names = _describe_training_log_streams(
        logs_client, job_id, retry_forever=wait, sleep=sleep
    )
    initial_events: tp.List[tp.Tuple[str, _CloudWatchEvent]] = []
    for stream_name in stream_names:
        events, positions[stream_name] = _read_training_log_stream(
            logs_client,
            stream_name,
            retry_forever=wait,
            sleep=sleep,
        )
        initial_events.extend((stream_name, event) for event in events)
    _write_cloudwatch_events(stream, initial_events, line_limit=CLOUDWATCH_INITIAL_LOG_LINES)

    if not wait:
        return

    saw_terminal_state = False
    while True:
        stream_names = _describe_training_log_streams(
            logs_client, job_id, retry_forever=True, sleep=sleep
        )
        events_to_write: tp.List[tp.Tuple[str, _CloudWatchEvent]] = []
        for stream_name in stream_names:
            events, positions[stream_name] = _read_training_log_stream(
                logs_client,
                stream_name,
                retry_forever=True,
                sleep=sleep,
                next_token=positions.get(stream_name),
            )
            events_to_write.extend((stream_name, event) for event in events)

        # A stream appearing after the first discovery is normally a newly
        # started instance. Its first read is capped by the CloudWatch request.
        _write_cloudwatch_events(stream, events_to_write)

        description = _call_aws_with_retry(
            lambda: sagemaker_client.describe_training_job(TrainingJobName=job_id),
            retry_forever=True,
            sleep=sleep,
        )
        terminal = description.get("TrainingJobStatus") in _TERMINAL_TRAINING_STATES
        if terminal and saw_terminal_state and not events_to_write:
            return
        saw_terminal_state = terminal
        sleep(poll)


def _describe_training_log_streams(
    logs_client,
    job_id: str,
    retry_forever: bool,
    sleep: tp.Callable[[float], None],
) -> tp.List[str]:
    stream_names: tp.List[str] = []
    next_token = None
    while True:
        request = {
            "logGroupName": _TRAINING_LOG_GROUP,
            "logStreamNamePrefix": job_id + "/",
            "orderBy": "LogStreamName",
            "limit": 50,
        }
        if next_token is not None:
            request["nextToken"] = next_token
        try:
            response = _call_aws_with_retry(
                lambda: logs_client.describe_log_streams(**request),
                retry_forever=retry_forever,
                sleep=sleep,
            )
        except Exception as error:
            if _aws_error_code(error) == "ResourceNotFoundException":
                return []
            raise
        stream_names.extend(item["logStreamName"] for item in response.get("logStreams", []))
        next_token = response.get("nextToken")
        if next_token is None:
            return stream_names


def _read_training_log_stream(
    logs_client,
    stream_name: str,
    retry_forever: bool,
    sleep: tp.Callable[[float], None],
    next_token: tp.Optional[str] = None,
) -> tp.Tuple[tp.List[_CloudWatchEvent], str]:
    request: tp.Dict[str, tp.Any] = {
        "logGroupName": _TRAINING_LOG_GROUP,
        "logStreamName": stream_name,
    }
    if next_token is None:
        request.update(startFromHead=False, limit=CLOUDWATCH_INITIAL_LOG_LINES)
    else:
        request.update(startFromHead=True, nextToken=next_token)
    response = _call_aws_with_retry(
        lambda: logs_client.get_log_events(**request),
        retry_forever=retry_forever,
        sleep=sleep,
    )
    return response.get("events", []), response["nextForwardToken"]


def _write_cloudwatch_events(stream, named_events, line_limit: tp.Optional[int] = None):
    named_events.sort(
        key=lambda item: (
            item[1].get("timestamp", 0),
            item[1].get("ingestionTime", 0),
            item[0],
        )
    )
    rendered = []
    for _, event in named_events:
        message = _clean_log_text(str(event.get("message", ""))).rstrip("\n")
        rendered.append(message + "\n")
    if line_limit is not None:
        rendered = "".join(rendered).splitlines(keepends=True)[-line_limit:]
    if rendered:
        stream.writelines(rendered)
        stream.flush()


def _aws_error_code(error: Exception) -> tp.Optional[str]:
    response = getattr(error, "response", None)
    if not isinstance(response, dict):
        return None
    error_details = response.get("Error", {})
    if not isinstance(error_details, dict):
        return None
    code = error_details.get("Code")
    return str(code) if code is not None else None


def _is_transient_aws_error(error: Exception) -> bool:
    code = _aws_error_code(error)
    if code in _TRANSIENT_AWS_ERROR_CODES:
        return True
    response = getattr(error, "response", None)
    if isinstance(response, dict):
        status = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        if status in {408, 429, 500, 502, 503, 504}:
            return True
    return type(error).__name__ in {
        "ConnectionClosedError",
        "ConnectTimeoutError",
        "EndpointConnectionError",
        "HTTPClientError",
        "ReadTimeoutError",
    }


def _call_aws_with_retry(
    operation: tp.Callable[[], tp.Any],
    retry_forever: bool,
    sleep: tp.Callable[[float], None] = time.sleep,
):
    attempt = 0
    while True:
        try:
            return operation()
        except Exception as error:
            attempt += 1
            if not _is_transient_aws_error(error):
                raise
            if not retry_forever and attempt >= 5:
                raise
            sleep(min(2 ** (attempt - 1), 30))
