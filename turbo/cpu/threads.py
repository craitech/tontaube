"""Thread defaults of Turbo's CPU engine and what the process may use.

Three pools: CB0 (the speech model's steps), the adapter (the flow head per frame) and the decoder. On 8 or more physical
cores 6 / 2 / 4 (6 / 2 / 2 won the CB0 and adapter split on a Ryzen 5800X and a 7800X3D; the time-batched decoder then needs 4
threads next to them: 33 to 37 ms per latent against 58 to 67 ms with 2, long-text real-time factor 0.92 to 0.96), else
max(2, P - 1 - D) / 1 / D with D = 2 decoder threads from 6 physical cores and 1 below, P the physical cores the process may
use: the cores of its CPU set, and at most as many as a container's CPU quota allows (cgroup v2 cpu.max, v1 cfs quota).
STREAM_MODEL_CPU_THREADS=cb0,adapter,decoder (three whole numbers, each at least 1) overrides. Threads are not pinned.
"""
import os
from pathlib import Path

ENV = "STREAM_MODEL_CPU_THREADS"


def usable_cpus() -> list:
    """The logical CPUs this process may run on (its affinity mask)."""
    try:
        return sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return list(range(os.cpu_count() or 1))


def physical_cores(cpus=None, sysfs="/sys/devices/system/cpu") -> int:
    """Physical cores among `cpus` (hardware threads of one core count once); the number of CPUs when the topology is unknown."""
    cpus = usable_cpus() if cpus is None else list(cpus)
    cores = set()
    for c in cpus:
        base = Path(sysfs) / f"cpu{c}" / "topology"
        try:
            cores.add((int((base / "physical_package_id").read_text()), int((base / "core_id").read_text())))
        except (OSError, ValueError):
            cores.add(("cpu", c))                    # unknown: this CPU counts as a core of its own
    return max(1, len(cores))


def cpu_quota(root="/sys/fs/cgroup"):
    """The CPUs a container's quota allows (a float), or None without a quota. cgroup v2: cpu.max "QUOTA PERIOD" / "max PERIOD";
    v1: cpu/cpu.cfs_quota_us and cpu.cfs_period_us (-1: none)."""
    root = Path(root)
    try:
        quota, period = (root / "cpu.max").read_text().split()[:2]
        return None if quota == "max" else int(quota) / int(period)
    except (OSError, ValueError):
        pass
    for d in (root / "cpu", root / "cpu,cpuacct", root):
        try:
            quota, period = int((d / "cpu.cfs_quota_us").read_text()), int((d / "cpu.cfs_period_us").read_text())
            return quota / period if quota > 0 and period > 0 else None
        except (OSError, ValueError):
            continue
    return None


def effective_cores(physical=None, quota="auto") -> int:
    """P: the physical cores the process may use, at most the container quota (rounded down, at least 1)."""
    p = physical_cores() if physical is None else physical
    q = cpu_quota() if quota == "auto" else quota
    return max(1, min(p, int(q))) if q else max(1, p)


def default_threads(p=None) -> tuple:
    """(cb0, adapter, decoder) for P physical cores (None: this process's)."""
    p = effective_cores() if p is None else p
    if p >= 8:
        return (6, 2, 4)
    d = 2 if p >= 6 else 1
    return (max(2, p - 1 - d), 1, d)


def parse_threads(text: str) -> tuple:
    """'6,2,4' -> (6, 2, 4). Raises ValueError with what is expected."""
    try:
        v = tuple(int(x) for x in text.replace(" ", "").split(","))
    except ValueError:
        v = ()
    if len(v) != 3 or min(v, default=0) < 1:
        raise ValueError(f"{ENV} must be three whole numbers, at least 1 each: cb0,adapter,decoder (e.g. 6,2,4), not {text!r}")
    return v


def resolve_threads(threads=None, environ=None) -> tuple:
    """threads (a (cb0, adapter, decoder) tuple or a string as the variable), else STREAM_MODEL_CPU_THREADS, else the defaults."""
    if threads is None:
        threads = (os.environ if environ is None else environ).get(ENV) or None
    if threads is None:
        return default_threads()
    if isinstance(threads, str):
        return parse_threads(threads)
    return parse_threads(",".join(str(int(t)) for t in threads))
