"""Check code style in Python, C++ and CUDA files.

Usage: uv run python tools/check.py [--fix]
"""

import argparse
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser(description="Check code style.")
    parser.add_argument("--fix", action="store_true", help="correct what can be corrected")
    fix = parser.parse_args().fix

    cpp_files = [
        str(path)
        for path in sorted((REPO / "cpp").rglob("*"))
        if path.suffix in {".h", ".cpp", ".cu", ".cuh"}
    ]
    commands = [
        ["ruff", "check", *(["--fix"] if fix else []), "."],
        ["ruff", "format", *([] if fix else ["--check"]), "."],
        ["clang-format", *(["-i"] if fix else ["--dry-run", "--Werror"]), *cpp_files],
    ]
    # Run everything, even after a failure, so that one run shows all problems.
    results = [subprocess.run(command, cwd=REPO).returncode for command in commands]
    return 1 if any(results) else 0


if __name__ == "__main__":
    sys.exit(main())
