"""Best-effort system provenance for benchmark artifacts.

`inferlab bench` talks HTTP, so it can observe the machine it runs on and the GPUs that
`nvidia-smi` exposes there -- not the server's disk, page cache, CUDA runtime or engine build.
Those go in `--engine-version` / `--note`, or stay unknown. Nothing here is guessed: a field
that cannot be read is `null`, and a missing tool degrades to an error string, never a failed
benchmark.
"""
from __future__ import annotations

import csv
import ctypes
import os
import platform
import re
import subprocess
from collections.abc import Sequence
from typing import Any

GPU_QUERY_FIELDS = (
    "index",
    "name",
    "uuid",
    "driver_version",
    "vbios_version",
    "memory.total",
    "pcie.link.gen.current",
    "pcie.link.width.current",
    "pcie.link.gen.max",
    "pcie.link.width.max",
)
GPU_CORE_FIELDS = ("index", "name", "uuid", "driver_version", "memory.total")

_CUDA_RE = re.compile(r"CUDA Version:\s*([0-9]+(?:\.[0-9]+)*)")
_NVCC_RE = re.compile(r"release\s+([0-9]+(?:\.[0-9]+)*)")


def _run(args: Sequence[str], timeout: float = 5.0) -> str | None:
    try:
        result = subprocess.run(
            list(args),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            encoding="utf-8",
            errors="replace",
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout


def _number_or_text(value: str | None) -> int | str | None:
    if value is None:
        return None
    text = value.strip()
    if not text or text.lower() in {"n/a", "[n/a]", "[not supported]", "not supported"}:
        return None
    try:
        return int(text)
    except ValueError:
        return text


def parse_gpu_query(text: str, fields: Sequence[str] = GPU_QUERY_FIELDS) -> list[dict[str, Any]]:
    """Parse `nvidia-smi --query-gpu=... --format=csv,noheader,nounits` output."""
    devices: list[dict[str, Any]] = []
    for row in csv.reader(line for line in text.splitlines() if line.strip()):
        values = [cell.strip() for cell in row]
        if len(values) < len(fields):
            continue
        record = dict(zip(fields, values, strict=False))
        devices.append(
            {
                "index": _number_or_text(record.get("index")),
                "name": record.get("name") or None,
                "uuid": record.get("uuid") or None,
                "driver": record.get("driver_version") or None,
                "vbios": record.get("vbios_version") or None,
                "memory_mib": _number_or_text(record.get("memory.total")),
                "pcie": {
                    "gen_current": _number_or_text(record.get("pcie.link.gen.current")),
                    "width_current": _number_or_text(record.get("pcie.link.width.current")),
                    "gen_max": _number_or_text(record.get("pcie.link.gen.max")),
                    "width_max": _number_or_text(record.get("pcie.link.width.max")),
                },
            }
        )
    return devices


def parse_cuda_version(text: str) -> str | None:
    """Driver-supported CUDA version from the `nvidia-smi` header, not the engine runtime."""
    match = _CUDA_RE.search(text)
    return match.group(1) if match else None


def parse_nvcc_version(text: str) -> str | None:
    match = _NVCC_RE.search(text)
    return match.group(1) if match else None


def _cpu_name() -> str | None:
    system = platform.system()
    try:
        if system == "Linux":
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    if line.lower().startswith("model name"):
                        value = line.split(":", 1)[1].strip()
                        if value:
                            return value
        elif system == "Darwin":
            out = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
            if out and out.strip():
                return out.strip()
        elif system == "Windows":
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            if isinstance(value, str) and value.strip():
                return " ".join(value.split())
    except (OSError, ImportError, ValueError):
        pass
    return platform.processor().strip() or None


def _ram_gib() -> float | None:
    system = platform.system()
    try:
        if system == "Linux":
            with open("/proc/meminfo", encoding="utf-8") as handle:
                for line in handle:
                    if line.startswith("MemTotal:"):
                        kib = int(line.split()[1])
                        return round(kib / 1024**2, 1)
        elif system == "Darwin":
            out = _run(["sysctl", "-n", "hw.memsize"])
            if out:
                return round(int(out.strip()) / 1024**3, 1)
        elif system == "Windows":

            class MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MemoryStatusEx()
            status.dwLength = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return round(status.ullTotalPhys / 1024**3, 1)
    except (OSError, ValueError, AttributeError):
        pass
    return None


def _gpu_info() -> dict[str, Any]:
    query = _run(
        [
            "nvidia-smi",
            f"--query-gpu={','.join(GPU_QUERY_FIELDS)}",
            "--format=csv,noheader,nounits",
        ]
    )
    fields: Sequence[str] = GPU_QUERY_FIELDS
    if query is None:
        # Older drivers can reject vBIOS/PCIe fields; keep the core identity if so.
        query = _run(
            [
                "nvidia-smi",
                f"--query-gpu={','.join(GPU_CORE_FIELDS)}",
                "--format=csv,noheader,nounits",
            ]
        )
        fields = GPU_CORE_FIELDS
    if query is None:
        return {
            "available": False,
            "error": "nvidia-smi not available",
            "driver_cuda": None,
            "devices": [],
        }

    devices = parse_gpu_query(query, fields)
    info: dict[str, Any] = {
        "available": bool(devices),
        "driver_cuda": None,
        "devices": devices,
    }
    if not devices:
        info["error"] = "nvidia-smi returned no devices"
    header = _run(["nvidia-smi"])
    if header:
        info["driver_cuda"] = parse_cuda_version(header)
    return info


def collect() -> dict[str, Any]:
    """Return a JSON-safe, best-effort description of the machine running inferlab."""
    nvcc = _run(["nvcc", "--version"])
    host = {
        "os": platform.system() or None,
        "os_release": platform.release() or None,
        "os_version": platform.version() or None,
        "machine": platform.machine() or None,
        "cpu": _cpu_name(),
        "cpu_count": os.cpu_count(),
        "ram_gib": _ram_gib(),
        "python": platform.python_version(),
        "cuda_toolkit": parse_nvcc_version(nvcc) if nvcc else None,
    }
    return {"host": host, "gpu": _gpu_info()}


if __name__ == "__main__":  # pragma: no cover - convenience for a manual check
    import json

    print(json.dumps(collect(), indent=2))
