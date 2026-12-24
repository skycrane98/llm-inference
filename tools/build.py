"""Build the C++/CUDA library and place it inside the Python package.

Usage: uv run python tools/build.py [--clean]
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BUILD_DIR = REPO / "build"


def visual_studio_environment() -> dict[str, str]:
    """Return the environment variables that the Visual Studio compiler needs.

    The compiler is not on the normal PATH. Visual Studio ships a script, vcvars64.bat, that sets
    it up for one terminal. We run that script and copy the variables, so that the user does not
    have to open a special terminal.
    """
    program_files = os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")
    vswhere = Path(program_files) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if not vswhere.exists():
        sys.exit("Visual Studio Build Tools not found. Install them with the C++ workload.")

    found = subprocess.run(
        [
            str(vswhere),
            *("-products", "*"),
            *("-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64"),
            "-latest",
            *("-property", "installationPath"),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if not found:
        sys.exit("Visual Studio is installed, but without the C++ workload.")

    vcvars = Path(found) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
    output = subprocess.run(
        f'cmd /s /c ""{vcvars}" >nul && set"', capture_output=True, text=True, check=True
    ).stdout
    return dict(line.split("=", 1) for line in output.splitlines() if "=" in line)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the C++/CUDA library.")
    parser.add_argument("--clean", action="store_true", help="delete build/ and start again")
    args = parser.parse_args()

    if args.clean and BUILD_DIR.exists():
        shutil.rmtree(BUILD_DIR)

    configure = [
        "cmake",
        *("-S", str(REPO)),
        *("-B", str(BUILD_DIR)),
        *("-G", "Ninja"),
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DPython_EXECUTABLE={sys.executable}",
    ]
    env = dict(os.environ)
    if sys.platform == "win32":
        env = visual_studio_environment()
        # Without this, CMake may pick another compiler on PATH, such as the one in Git Bash.
        configure.append("-DCMAKE_CXX_COMPILER=cl")

    for tool in ("cmake", "ninja", "nvcc"):
        if shutil.which(tool, path=env.get("PATH") or env.get("Path")) is None:
            sys.exit(f"{tool} not found on PATH. See docs/steps/01-scaffold.md.")

    for command in (configure, ["cmake", "--build", str(BUILD_DIR)]):
        result = subprocess.run(command, env=env)
        if result.returncode != 0:
            sys.exit(result.returncode)
    print("Build finished: python/llm_inference/_native")


if __name__ == "__main__":
    main()
