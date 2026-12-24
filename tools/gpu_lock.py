"""Make sure only one job uses the GPU at a time, across all git worktrees.

Usage:
    uv run python tools/gpu_lock.py acquire --task 02
    uv run python tools/gpu_lock.py status
    uv run python tools/gpu_lock.py release --task 02

The lock is a small file in the git directory that all worktrees of this clone share. It is a
promise between users of the GPU: it does not stop a program that never asks for the lock.

Exit codes: 0 = success (for status: the GPU is free), 1 = the GPU is locked or the lock is not
yours, 2 = wrong usage.
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def git_path(*args: str) -> Path:
    result = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", *args], capture_output=True, text=True
    )
    if result.returncode != 0:
        sys.exit(f"Not in a git repository: {result.stderr.strip()}")
    return Path(result.stdout.strip())


def lock_path() -> Path:
    return git_path("--git-common-dir") / "gpu.lock"


def read_lock(path: Path) -> dict[str, str] | None:
    """Return the lock's contents, or None if nobody holds it."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    try:
        lock = json.loads(text)
        return {key: str(lock[key]) for key in ("task", "owner", "started")}
    except (ValueError, TypeError, KeyError):
        # Damaged, or caught in the instant between being created and written. Still a lock.
        return {"task": "unknown", "owner": "unknown", "started": "unknown"}


def describe(lock: dict[str, str]) -> str:
    return f"task {lock['task']}, since {lock['started']}, in {lock['owner']}"


def acquire(path: Path, task: str, owner: str) -> int:
    lock = {
        "task": task,
        "owner": owner,
        "started": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    try:
        # O_EXCL makes "check that it does not exist" and "create it" one step in the operating
        # system. Checking first and creating second would let two processes both succeed.
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        holder = read_lock(path)
        print(f"GPU is locked: {describe(holder)}" if holder else "GPU was locked. Try again.")
        return 1
    with os.fdopen(fd, "w", encoding="utf-8") as file:
        json.dump(lock, file)
    print(f"GPU lock acquired: {describe(lock)}")
    return 0


def release(path: Path, task: str, owner: str) -> int:
    lock = read_lock(path)
    if lock is None:
        print("GPU is not locked.")
        return 1
    if (lock["task"], lock["owner"]) != (task, owner):
        print(f"Not your lock: {describe(lock)}")
        print("Do not delete it. Ask the person who runs this project.")
        return 1
    path.unlink()
    print("GPU lock released.")
    return 0


def status(path: Path) -> int:
    lock = read_lock(path)
    print(f"GPU is locked: {describe(lock)}" if lock else "GPU is free.")
    return 1 if lock else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Share the one GPU between worktrees.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("acquire", "release"):
        commands.add_parser(name).add_argument("--task", required=True, help="for example 02")
    commands.add_parser("status")
    args = parser.parse_args()

    path = lock_path()
    if args.command == "status":
        return status(path)
    owner = str(git_path("--show-toplevel"))
    if args.command == "acquire":
        return acquire(path, args.task, owner)
    return release(path, args.task, owner)


if __name__ == "__main__":
    sys.exit(main())
