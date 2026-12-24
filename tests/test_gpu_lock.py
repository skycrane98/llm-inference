"""Tests for the GPU lock, using temporary git worktrees. No GPU needed."""

import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "tools" / "gpu_lock.py"


def start(worktree: Path, *args: str) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [sys.executable, str(SCRIPT), *args],
        cwd=worktree,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


def run(worktree: Path, *args: str) -> tuple[int, str]:
    process = start(worktree, *args)
    output, _ = process.communicate(timeout=30)
    return process.returncode, output


@pytest.fixture
def worktrees(tmp_path: Path) -> tuple[Path, Path]:
    """Two worktrees of a new repository. The real project's lock is never touched."""
    main, other = tmp_path / "main", tmp_path / "other"

    def git(*args: str) -> None:
        identity = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
        subprocess.run(["git", *identity, *args], check=True, capture_output=True)

    git("init", str(main))
    git("-C", str(main), "commit", "--allow-empty", "-m", "first")
    git("-C", str(main), "worktree", "add", str(other))
    return main, other


def test_second_worktree_cannot_take_the_lock(worktrees):
    main, other = worktrees
    assert run(main, "acquire", "--task", "02")[0] == 0

    code, output = run(other, "acquire", "--task", "04")
    assert code == 1
    assert "task 02" in output

    assert run(main, "release", "--task", "02")[0] == 0
    assert run(other, "acquire", "--task", "04")[0] == 0


def test_only_one_of_many_simultaneous_attempts_wins(worktrees):
    processes = [start(worktrees[i % 2], "acquire", "--task", str(i)) for i in range(12)]
    for process in processes:
        process.communicate(timeout=60)
    assert sorted(process.returncode for process in processes) == [0] + [1] * 11


def test_only_the_owner_can_release(worktrees):
    main, other = worktrees
    run(main, "acquire", "--task", "02")
    assert run(other, "release", "--task", "02")[0] == 1  # right task, wrong worktree
    assert run(main, "release", "--task", "03")[0] == 1  # right worktree, wrong task
    assert run(main, "status")[0] == 1  # still locked


def test_status_reports_free_and_locked(worktrees):
    main, other = worktrees
    assert run(main, "status") == (0, "GPU is free.\n")
    run(main, "acquire", "--task", "02")
    code, output = run(other, "status")
    assert code == 1
    assert "task 02" in output


def test_a_damaged_lock_still_counts_as_locked(worktrees):
    main, _ = worktrees
    (main / ".git" / "gpu.lock").write_text("not json")
    assert run(main, "acquire", "--task", "02")[0] == 1
    assert run(main, "release", "--task", "02")[0] == 1
