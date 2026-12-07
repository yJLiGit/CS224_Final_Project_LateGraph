"""Run the job lines '<script> <args...>' of a file from the repository root, N jobs at a time.

  python scripts/jobs/jobrunner.py scripts/jobs/main_jobs.txt 6 main     # logs go to $LATEGRAPH_HOME/logs/main/

Each job waits for the checkpoints it depends on: the one given by '--model <tag>' plus any listed after '# needs:'
(file names inside $LATEGRAPH_HOME/checkpoints). Experiments can therefore be queued behind the training jobs they
need.
"""
import argparse
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

REPO = str(Path(__file__).resolve().parents[2])
HOME = Path(os.environ.get("LATEGRAPH_HOME", os.path.expanduser("~/.cache/lategraph")))
CKPT = HOME / "checkpoints"


def parse(line):
    """Split a job line into the command, its arguments and the checkpoint files it requires."""
    command, _, needs = line.partition("# needs:")
    parts = shlex.split(command)
    required = needs.split()
    if "--model" in parts:
        required.append(parts[parts.index("--model") + 1] + ".pt")
    return command.strip(), parts, required


def log_name(i, command):
    """Log file name for job i, built from its number, the script name and its arguments."""
    words = command.split()
    arguments = "_".join(w.strip("-").replace("/", "-").replace(":", "") for w in words[1:])
    return f"{i:03d}_" + Path(words[0]).stem + "_" + arguments[:120]


def ready(job):
    """True if every checkpoint the job requires is present."""
    return all((CKPT / name).exists() for name in job[3])


def main():
    """Launch jobs whose checkpoints are present, no more than N at once, until all jobs have run."""
    parser = argparse.ArgumentParser(description="Run the job lines of a file, N at a time.")
    parser.add_argument("jobs", help="a file of job lines ('#' starts a comment line)")
    parser.add_argument("n", type=int, help="jobs at a time")
    parser.add_argument("prefix", help="the log folder: $LATEGRAPH_HOME/logs/<prefix>")
    args = parser.parse_args()
    lines = [line.strip() for line in open(args.jobs) if line.strip() and not line.startswith("#")]
    logs = HOME / "logs" / args.prefix
    logs.mkdir(parents=True, exist_ok=True)
    todo = [(i,) + parse(line) for i, line in enumerate(lines)]
    running, failed, reported, started = [], 0, set(), time.time()
    clock = lambda: f"[{time.time() - started:6.0f}s]"
    while todo or running:
        while len(running) < args.n:
            job = next((j for j in todo if ready(j)), None)
            if job is None:
                break
            todo.remove(job)
            i, command, parts, _ = job
            log = open(logs / (log_name(i, command) + ".log"), "w")
            process = subprocess.Popen([sys.executable, "-W", "ignore"] + parts, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
            running.append((process, i, command, log, time.time()))
            print(f"{clock()} start {i}: {command}", flush=True)
        for entry in list(running):
            process, i, command, log, since = entry
            if process.poll() is None:
                continue
            log.close()
            running.remove(entry)
            failed += process.returncode != 0
            last = open(logs / (log_name(i, command) + ".log")).read().strip().splitlines()[-1:] or [""]
            print(f"{clock()} done {i} ({process.returncode}, {(time.time() - since) / 60:.1f} min): {command} | {last[0][:120]}",
                  flush=True)
        if todo and not running and not any(ready(j) for j in todo):
            missing = sorted({name for j in todo for name in j[3] if not (CKPT / name).exists()})
            if tuple(missing) not in reported:
                print(f"{clock()} waiting for {len(missing)} checkpoints, e.g. {missing[:3]}", flush=True)
                reported.add(tuple(missing))
        time.sleep(2)
    print(f"ALL_DONE ({failed} failed)", flush=True)


if __name__ == "__main__":
    main()
