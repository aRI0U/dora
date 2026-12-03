# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
The info commands gets the information on a Sheep or XP and can be used
to retrieve the job status, logs etc.
"""
from functools import partial
import json
import os
import shutil
import sys

from .main import DecoratedMain
from .shep import Sheep, Shepherd
from .log import simple_log, fatal
from .sagemaker import (
    CLOUDWATCH_INITIAL_LOG_LINES,
    SagemakerJob,
    ensure_background_log_stream,
    ensure_logs_synced,
)

log = partial(simple_log, "Info:")


def show_job_log(sheep: Sheep, tail: bool):
    log_path = sheep.log
    if log_path is None:
        fatal("No log, sheep hasn't been scheduled yet.")
    tail_lines = 200
    if isinstance(sheep.job, SagemakerJob):
        if tail:
            ensure_background_log_stream(sheep.job.job_id, log_path)
            tail_lines = CLOUDWATCH_INITIAL_LOG_LINES
        else:
            ensure_logs_synced(sheep.job.job_id, log_path)
    if not log_path.exists():
        fatal(f"Log {log_path} does not exist")
    if tail:
        os.execvp("tail", ["tail", "-n", str(tail_lines), "-f", log_path])
    else:
        with log_path.open() as stream:
            shutil.copyfileobj(stream, sys.stdout, 4096)


def info_action(args, main: DecoratedMain):
    shepherd = Shepherd(main)
    if args.job_id is not None:
        if len(args.argv) > 0:
            fatal("If a job id is provided, you shouldn't pass argv.")
        sheep = shepherd.get_sheep_from_job_id(args.job_id)
        if sheep is None:
            fatal("Could not find any matching sheep")
    else:
        sheep = shepherd.get_sheep_from_argv(args.argv)
    log("Found sheep", sheep)
    log("Folder is", sheep.xp.folder)
    if sheep.log:
        log("Main log is", sheep.log)
    if args.metrics:
        metrics = main.get_xp_history(sheep.xp)
        out = f"Metrics[{len(metrics)}]: "
        if metrics:
            out += json.dumps(metrics[-1])
        log(out)
    if args.cancel:
        if sheep.job is None:
            log("Could not cancel non existing job")
        elif sheep.is_done():
            log("Job is not running")
        else:
            shepherd.cancel_lazy(sheep=sheep)
            shepherd.commit()
    if args.log:
        show_job_log(sheep, tail=False)
    if args.tail:
        show_job_log(sheep, tail=True)
