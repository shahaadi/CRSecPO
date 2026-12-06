"""Grade durable answer snapshots with a hosted or local judge."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
import uuid

from .collection_exports import lock_data_paths
from .evaluation import (_backend_from_config, _verify_protocol, completed_validation_report,
                         grade_deferred_evaluation, write_validation_counts)
from .json_io import atomic_write_json
from .progress import report as report_progress, watch


def submit(queue, destination, config, *, validation=False):
    """Enqueue only after the answer snapshot and generation journal are durable."""
    record = {"destination": str(Path(destination).resolve()), "config": config, "validation": validation}
    # Producers run serially within one stage. The suffix prevents collisions.
    atomic_write_json(Path(queue) / f"{time.monotonic_ns():022d}-{uuid.uuid4().hex}.job", record)


def validation_snapshot_directories(arm):
    # Archiving may overlap discovery and briefly leave both spellings visible.
    names = {"validation_answers.json", "validation_answers.json.gz"}
    return sorted({path.parent for path in Path(arm).glob("validation/step-*/*/validation_answers.json*")
                   if path.name in names and path.is_file()})


def submit_validation_arm(queue, arm, config):
    for destination in validation_snapshot_directories(arm):
        if not completed_validation_report(destination):
            submit(queue, destination, config, validation=True)


def drain(queue, *, parent=None, poll_interval=0.15, local=False):
    queue = Path(queue)
    with lock_data_paths(queue / "grade_worker"):
        _drain(queue, parent, poll_interval, local)


def _finish_test_job(done):
    destination = Path(json.loads(done.read_text())["destination"])
    (destination / "test_answers.json").unlink(missing_ok=True)
    done.unlink()


def _drain(queue, parent, poll_interval, local):
    # A completed marker survives interruption during snapshot retirement.
    for done in queue.glob("*.graded"):
        _finish_test_job(done)
    backend = backend_key = None
    original_cache = os.environ.get("CRSECPO_JUDGE_CACHE")
    while True:
        # Read the sentinel before listing jobs: no more jobs can arrive after
        # it is visible, so even the final enqueue cannot be lost.
        finished = (queue / "finish").is_file()
        if parent is not None and os.getppid() != parent:
            raise RuntimeError("judge queue owner exited before draining")
        jobs = sorted(queue.glob("*.job"))
        for position, job in enumerate(jobs, 1):
            if parent is not None and os.getppid() != parent:
                raise RuntimeError("judge queue owner exited before draining")
            record = json.loads(job.read_text())
            destination = Path(record["destination"])
            validation = record["validation"]
            if validation and completed_validation_report(destination):
                job.unlink()
                continue
            config = record["config"]
            provider = config["judge_model"].get("provider")
            if local and provider:
                raise ValueError("the local worker requires a frozen local judge")
            if not local and provider != "openai":
                raise ValueError("the background worker accepts only API judges")
            cache = original_cache
            if not validation:
                cache = os.environ.get("CRSECPO_SWEEP_JUDGE_CACHE") or cache
            fresh = bool(cache) and _verify_protocol(destination).get("fresh_grades", False)
            # Fresh jobs may deduplicate internally, but their grades cannot come
            # from the persistent cache or another fresh job's in-memory cache.
            key = (config["judge_model"], config.get("judge_max_completion_tokens"), cache, destination if fresh else None)
            if local:
                key += (config.get("judge_device", "cpu"), config.get("judge_dtype", config.get("dtype", "auto")))
            if key != backend_key:
                backend = None  # Release the previous judge before allocating its replacement.
                if cache is None:
                    os.environ.pop("CRSECPO_JUDGE_CACHE", None)
                else:
                    os.environ["CRSECPO_JUDGE_CACHE"] = cache
                try:
                    backend = _backend_from_config(config, judge=True, fresh_grades=fresh)
                finally:
                    if original_cache is None:
                        os.environ.pop("CRSECPO_JUDGE_CACHE", None)
                    else:
                        os.environ["CRSECPO_JUDGE_CACHE"] = original_cache
                backend_key = key
            with watch("grading saved answers"):
                split = "validation" if validation else "test"
                report_progress(destination, f"grading saved {split} answers, {len(jobs) - position} more jobs queued")
                report = grade_deferred_evaluation(destination, backend, validation=validation)
            if validation:
                write_validation_counts(destination, report)
                job.unlink()
            else:
                done = job.with_suffix(".graded")
                job.replace(done)
                _finish_test_job(done)
            report_progress(destination, "saved grades and metrics")
        if finished:
            (queue / "drained").touch()
            return
        time.sleep(poll_interval)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    worker = sub.add_parser("worker")
    worker.add_argument("queue", type=Path)
    worker.add_argument("--parent", type=int)
    worker.add_argument("--local", action="store_true", help="Grade with a local model after generation exits")
    for name in ("test", "validation-arm"):
        enqueue = sub.add_parser(name)
        enqueue.add_argument("queue", type=Path)
        enqueue.add_argument("destination", type=Path)
        enqueue.add_argument("config", type=Path)
    args = cli.parse_args(argv)
    if args.command == "worker":
        drain(args.queue, parent=args.parent, local=args.local)
    else:
        config = json.loads(args.config.read_text())
        if args.command == "validation-arm":
            submit_validation_arm(args.queue, args.destination, config["validation_judge_config"])
        else:
            submit(args.queue, args.destination, config)


if __name__ == "__main__":
    main()
