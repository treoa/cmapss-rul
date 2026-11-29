"""Run a stage of experiments in a process pool. Finished tasks are skipped, so runs resume.

Example:
    python scripts/run.py --stage 1 --shard 0 --num-shards 6 --workers 64
"""

import argparse
import multiprocessing as mp
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cmapss_rul import paths, tasks  # noqa: E402


def cost(task: tasks.Task) -> float:
    """Rough relative run time, used to start long fits first and balance shards."""
    if task.model == "XGBoost":
        return task.params["window"] * 0.01
    size = task.params.get("hidden", task.params.get("width"))
    scale = 2.0 if task.dataset in ("FD002", "FD004") else 1.0
    return scale * task.params["window"] * size


def collect(stage: int, experiment: str | None) -> list[tasks.Task]:
    stages = tasks.first_stage() if stage == 1 else tasks.second_stage(paths.runs_dir())
    if experiment:
        stages = {experiment: stages[experiment]}
    unique = {t.task_id: t for group in stages.values() for t in group}
    return sorted(unique.values(), key=lambda t: (-cost(t), t.task_id))


def execute(task: tasks.Task, save: bool) -> str:
    folder = paths.checkpoint_dir() if save else None
    result = tasks.run_task(task, paths.data_dir(), folder)
    tasks.write_result(paths.runs_dir(), result)
    return (
        f"{task.dataset} {task.model} w{task.params['window']} {task.split}{task.fold} "
        f"seed{task.seed} val {result['score']['RMSE']:.3f} {result['seconds']:.0f}s"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", type=int, choices=(1, 2), default=1)
    parser.add_argument("--experiment", help="run only one named experiment of the stage")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--list", action="store_true", help="print task counts and exit")
    args = parser.parse_args()

    selected = collect(args.stage, args.experiment)[args.shard :: args.num_shards]
    pending = [t for t in selected if tasks.load_result(paths.runs_dir(), t) is None]
    print(f"{len(selected)} tasks in shard, {len(pending)} still to run", flush=True)
    if args.list:
        return 0

    failures, started = 0, time.time()
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        jobs = {pool.submit(execute, t, t.test): t for t in pending}
        for done, job in enumerate(as_completed(jobs), 1):
            try:
                line = job.result()
            except Exception:
                failures += 1
                line = f"FAILED {jobs[job]}\n{traceback.format_exc()}"
            print(f"[{done}/{len(pending)} {time.time() - started:.0f}s] {line}", flush=True)
    print(f"finished with {failures} failures", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
