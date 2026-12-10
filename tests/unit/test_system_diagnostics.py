"""Unit tests for Apple Silicon hardware and memory pressure diagnostics."""

import sys

import pytest

from insightops.core.config import Settings
from insightops.core.system import (
    MemoryPressureStatus,
    RawMemorySnapshot,
    collect_raw_memory_snapshot,
    evaluate_system_diagnostics,
)


def _make_snapshot(
    *,
    machine_arch: str = "arm64",
    available_memory_mib: float = 4096.0,
    swap_total_mib: float = 10240.0,
    swap_used_mib: float = 2048.0,
    swap_used_percent: float = 20.0,
) -> RawMemorySnapshot:
    return RawMemorySnapshot(
        machine_arch=machine_arch,
        system_name="Darwin",
        platform_release="25.5.0",
        python_version="3.12.8",
        cpu_count_logical=8,
        total_memory_mib=16384.0,
        available_memory_mib=available_memory_mib,
        memory_used_percent=75.0,
        swap_total_mib=swap_total_mib,
        swap_used_mib=swap_used_mib,
        swap_used_percent=swap_used_percent,
        process_rss_mib=64.0,
    )


def test_diagnostics_healthy_arm64() -> None:
    """Healthy arm64 snapshot yields HEALTHY status and zero warnings."""
    settings = Settings(_env_file=None)
    report = evaluate_system_diagnostics(settings, snapshot=_make_snapshot())

    assert report.is_native_arm64 is True
    assert report.pressure_status == MemoryPressureStatus.HEALTHY
    assert report.warnings == []


def test_diagnostics_low_memory() -> None:
    """Available memory below threshold classifies as LOW_MEMORY."""
    settings = Settings(_env_file=None, memory_warn_available_mib=1024)
    report = evaluate_system_diagnostics(
        settings,
        snapshot=_make_snapshot(available_memory_mib=512.0),
    )

    assert report.pressure_status == MemoryPressureStatus.LOW_MEMORY
    assert len(report.warnings) == 1
    assert "Available RAM" in report.warnings[0]


def test_diagnostics_elevated_swap_by_mib_and_percent() -> None:
    """Swap above MiB or percent threshold classifies as ELEVATED_SWAP."""
    settings = Settings(
        _env_file=None,
        swap_warn_used_mib=8192,
        swap_warn_percent=80.0,
    )

    by_mib = evaluate_system_diagnostics(
        settings,
        snapshot=_make_snapshot(swap_used_mib=8500.0, swap_used_percent=50.0),
    )
    assert by_mib.pressure_status == MemoryPressureStatus.ELEVATED_SWAP

    by_percent = evaluate_system_diagnostics(
        settings,
        snapshot=_make_snapshot(swap_used_mib=1000.0, swap_used_percent=85.0),
    )
    assert by_percent.pressure_status == MemoryPressureStatus.ELEVATED_SWAP


def test_diagnostics_critical_when_low_ram_and_elevated_swap() -> None:
    """Simultaneous low RAM and elevated swap classifies as CRITICAL."""
    settings = Settings(_env_file=None, memory_warn_available_mib=1024, swap_warn_used_mib=8192)
    report = evaluate_system_diagnostics(
        settings,
        snapshot=_make_snapshot(
            available_memory_mib=400.0,
            swap_used_mib=9000.0,
            swap_used_percent=88.0,
        ),
    )

    assert report.pressure_status == MemoryPressureStatus.CRITICAL
    assert len(report.warnings) == 2


def test_diagnostics_zero_swap_and_non_arm64_warning() -> None:
    """Zero swap total does not trigger swap warning; non-arm64 emits arch warning."""
    settings = Settings(_env_file=None)
    report = evaluate_system_diagnostics(
        settings,
        snapshot=_make_snapshot(
            machine_arch="x86_64",
            swap_total_mib=0.0,
            swap_used_mib=0.0,
            swap_used_percent=0.0,
        ),
    )

    assert report.is_native_arm64 is False
    assert report.pressure_status == MemoryPressureStatus.HEALTHY
    assert len(report.warnings) == 1
    assert "Non-arm64" in report.warnings[0]


def test_collect_live_memory_snapshot() -> None:
    """Live snapshot returns positive memory and process RSS telemetry."""
    snapshot = collect_raw_memory_snapshot()
    assert snapshot.total_memory_mib > 0
    assert snapshot.available_memory_mib >= 0
    assert snapshot.process_rss_mib > 0
    assert snapshot.cpu_count_logical >= 1


@pytest.mark.skipif(sys.platform != "darwin", reason="Apple Silicon check applies to macOS hosts")
def test_running_native_arm64_on_macos() -> None:
    """Verify tests execute under native Apple Silicon arm64 on macOS."""
    snapshot = collect_raw_memory_snapshot()
    assert snapshot.machine_arch == "arm64"
