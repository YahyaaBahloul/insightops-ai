"""Apple Silicon hardware, memory, and swap pressure diagnostics."""

import os
import platform
from datetime import UTC, datetime
from enum import StrEnum

import psutil
from pydantic import BaseModel, ConfigDict, Field

from insightops.core.config import Settings

_BYTES_PER_MIB = 1024 * 1024


class MemoryPressureStatus(StrEnum):
    """Classified host memory and swap pressure levels."""

    HEALTHY = "healthy"
    ELEVATED_SWAP = "elevated_swap"
    LOW_MEMORY = "low_memory"
    CRITICAL = "critical"


class RawMemorySnapshot(BaseModel):
    """Point-in-time host architecture, RAM, swap, and process RSS telemetry."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    machine_arch: str
    system_name: str
    platform_release: str
    python_version: str
    cpu_count_logical: int
    total_memory_mib: float
    available_memory_mib: float
    memory_used_percent: float
    swap_total_mib: float
    swap_used_mib: float
    swap_used_percent: float
    process_rss_mib: float


class SystemDiagnosticsReport(BaseModel):
    """Evaluated hardware and memory pressure report for the running host."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    snapshot: RawMemorySnapshot
    is_native_arm64: bool
    pressure_status: MemoryPressureStatus
    warnings: list[str]
    collected_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


def collect_raw_memory_snapshot() -> RawMemorySnapshot:
    """Collect current host architecture, memory, swap, and process RSS metrics."""
    virtual_mem = psutil.virtual_memory()
    swap_mem = psutil.swap_memory()
    process_rss = psutil.Process().memory_info().rss

    return RawMemorySnapshot(
        machine_arch=platform.machine(),
        system_name=platform.system(),
        platform_release=platform.release(),
        python_version=platform.python_version(),
        cpu_count_logical=os.cpu_count() or 1,
        total_memory_mib=round(virtual_mem.total / _BYTES_PER_MIB, 2),
        available_memory_mib=round(virtual_mem.available / _BYTES_PER_MIB, 2),
        memory_used_percent=round(float(virtual_mem.percent), 2),
        swap_total_mib=round(swap_mem.total / _BYTES_PER_MIB, 2),
        swap_used_mib=round(swap_mem.used / _BYTES_PER_MIB, 2),
        swap_used_percent=round(float(swap_mem.percent), 2),
        process_rss_mib=round(process_rss / _BYTES_PER_MIB, 2),
    )


def evaluate_system_diagnostics(
    settings: Settings,
    snapshot: RawMemorySnapshot | None = None,
) -> SystemDiagnosticsReport:
    """Evaluate host architecture and memory pressure against configured thresholds."""
    active_snapshot = snapshot if snapshot is not None else collect_raw_memory_snapshot()
    warnings: list[str] = []

    is_native_arm64 = active_snapshot.machine_arch == "arm64"
    if not is_native_arm64:
        warnings.append(
            f"Non-arm64 architecture detected ({active_snapshot.machine_arch}); "
            "native Apple Silicon arm64 is recommended."
        )

    low_memory = active_snapshot.available_memory_mib < settings.memory_warn_available_mib
    if low_memory:
        warnings.append(
            f"Available RAM ({active_snapshot.available_memory_mib:.1f} MiB) is below "
            f"warning threshold ({settings.memory_warn_available_mib} MiB)."
        )

    elevated_swap = active_snapshot.swap_total_mib > 0 and (
        active_snapshot.swap_used_mib >= settings.swap_warn_used_mib
        or active_snapshot.swap_used_percent >= settings.swap_warn_percent
    )
    if elevated_swap:
        warnings.append(
            f"Swap usage is elevated ({active_snapshot.swap_used_mib:.1f} MiB, "
            f"{active_snapshot.swap_used_percent:.1f}%)."
        )

    if low_memory and elevated_swap:
        pressure_status = MemoryPressureStatus.CRITICAL
    elif low_memory:
        pressure_status = MemoryPressureStatus.LOW_MEMORY
    elif elevated_swap:
        pressure_status = MemoryPressureStatus.ELEVATED_SWAP
    else:
        pressure_status = MemoryPressureStatus.HEALTHY

    return SystemDiagnosticsReport(
        snapshot=active_snapshot,
        is_native_arm64=is_native_arm64,
        pressure_status=pressure_status,
        warnings=warnings,
    )
