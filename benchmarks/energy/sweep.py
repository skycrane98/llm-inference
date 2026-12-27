"""Measures speed and energy of the 27B with different limits for the GPU clock.

    uv run python benchmarks/energy/sweep.py --power-mode "Turbo"

Changing the limit needs a terminal with administrator rights. The script only lowers the highest
clock that the GPU may use. It never raises a clock, a voltage or the power.

The limit is always removed at the end, also after an error or Ctrl+C. A second process does the
same if this one is killed or its window is closed. A restart of the computer removes it as well.

With --dry-run, everything runs except the changes of the clock. This needs no special rights.
"""

import argparse
import ctypes
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pynvml

from llm_inference.bench.machine import gpu_is_locked

# In MHz. None: no limit. Without one, the GPU runs at about 2,100 to 2,200 MHz in our benchmark.
# The order is mixed, so that a GPU that gets warmer cannot look like an effect of the clock. The
# runs without a limit at both ends show if something else changed meanwhile.
LIMITS = [None, 1500, 900, 2100, 1200, 1800, 700, 1650, 1050, 1950, 1350, None]
CHECK_LIMIT = 1200  # for the test whether this GPU obeys at all
LOG = Path(tempfile.gettempdir()) / "llm-inference-clock-limit.log"

_SYNCHRONIZE = 0x00100000  # the right to wait for a process
_FOREVER = 0xFFFFFFFF


class Clock:
    """The limit of the GPU clock."""

    def __init__(self, dry_run: bool) -> None:
        pynvml.nvmlInit()
        self._gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
        self._dry_run = dry_run
        # The lowest clock stays possible, so the GPU can still rest.
        self._lowest = min(pynvml.nvmlDeviceGetSupportedGraphicsClocks(self._gpu, self._memory()))

    def _memory(self) -> int:
        return max(pynvml.nvmlDeviceGetSupportedMemoryClocks(self._gpu))

    def limit(self, mhz: int | None) -> None:
        if mhz is None:
            self.restore()
        elif not self._dry_run:
            pynvml.nvmlDeviceSetGpuLockedClocks(self._gpu, self._lowest, mhz)

    def restore(self) -> None:
        if not self._dry_run:
            pynvml.nvmlDeviceResetGpuLockedClocks(self._gpu)

    def highest_under_load(self) -> int:
        """In MHz, during two seconds of work."""
        code = "from llm_inference import _native; _native.read_seconds(2**32, 400)"
        work = subprocess.Popen([sys.executable, "-c", code])
        seen = []
        while work.poll() is None:
            seen.append(pynvml.nvmlDeviceGetClockInfo(self._gpu, pynvml.NVML_CLOCK_GRAPHICS))
            time.sleep(0.05)
        if work.returncode != 0:
            sys.exit("The test program failed.")
        # At the start, the GPU still has its old clock.
        return max(seen[len(seen) // 2 :])


def restore_when_gone(process_id: int, dry_run: bool) -> None:
    """Waits until the other process has ended, for whatever reason, and then removes the limit."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.WaitForSingleObject.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
    process = kernel32.OpenProcess(_SYNCHRONIZE, False, process_id)
    if process:
        LOG.write_text(f"waiting for process {process_id}\n", encoding="utf-8")
        kernel32.WaitForSingleObject(process, _FOREVER)
    Clock(dry_run).restore()
    with LOG.open("a", encoding="utf-8") as log:
        log.write("limit removed" + (" (dry run)" if dry_run else "") + "\n")


def start_guard(process_id: int, dry_run: bool) -> None:
    """Starts the second process, and returns when it is ready."""
    LOG.unlink(missing_ok=True)
    command = [sys.executable, __file__, "--restore-when-gone", str(process_id)]
    if dry_run:
        command.append("--dry-run")
    # Detached: neither Ctrl+C nor closing the window reaches it.
    subprocess.Popen(
        command,
        creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(100):
        if LOG.exists() and "waiting" in LOG.read_text(encoding="utf-8"):
            return
        time.sleep(0.1)
    sys.exit("The process that would restore the clock did not start. Nothing was changed.")


def measure(limit: int | None, power_mode: str, output: Path | None) -> None:
    """One normal benchmark. The limit becomes a part of the power mode in the result file."""
    mode = power_mode if limit is None else f"{power_mode}, GPU at most {limit} MHz"
    command = [sys.executable, "-m", "llm_inference.bench", "engine", "--task", "23"]
    command += ["--power-mode", mode, "--backend", "cuda", "--model", "Qwen3.8-27B-INT4"]
    if output is not None:
        command += ["--output", str(output)]
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--power-mode", help="the laptop's own mode, for example Turbo")
    parser.add_argument("--limits", type=int, nargs="+", help="in MHz, instead of the full list")
    parser.add_argument("--output", type=Path, help="folder for the results, instead of results/")
    parser.add_argument("--dry-run", action="store_true", help="never change the clock")
    parser.add_argument("--restore-when-gone", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.restore_when_gone is not None:
        restore_when_gone(args.restore_when_gone, args.dry_run)
        return

    if not args.power_mode:
        parser.error("--power-mode is required")
    if not args.dry_run and not ctypes.windll.shell32.IsUserAnAdmin():
        sys.exit("Start this in a terminal with administrator rights, or use --dry-run.")
    if not gpu_is_locked():
        sys.exit("Take the GPU lock first: uv run python tools/gpu_lock.py acquire --task 23")

    clock = Clock(args.dry_run)
    start_guard(ctypes.windll.kernel32.GetCurrentProcessId(), args.dry_run)
    try:
        clock.limit(CHECK_LIMIT)
        highest = clock.highest_under_load()
        print(f"With a limit of {CHECK_LIMIT} MHz, the GPU runs at {highest} MHz.", flush=True)
        if highest > CHECK_LIMIT + 50 and not args.dry_run:
            sys.exit("This GPU does not obey the limit. The limit is removed again.")
        limits = [None, *args.limits, None] if args.limits else LIMITS
        for number, limit in enumerate(limits, start=1):
            name = "no limit" if limit is None else f"at most {limit} MHz"
            print(f"\n--- {number} of {len(limits)}: {name} ---", flush=True)
            clock.limit(limit)
            measure(limit, args.power_mode, args.output)
    finally:
        clock.restore()
        print("\nThe limit of the GPU clock is removed.")
    print(f"Without a limit, the GPU now runs at up to {clock.highest_under_load()} MHz.")


if __name__ == "__main__":
    main()
