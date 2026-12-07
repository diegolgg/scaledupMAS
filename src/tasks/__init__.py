"""Benchmark TaskAdapter implementations for ScaleMAS."""

from tasks.audit.task import ContradictionAuditTask
from tasks.mock_task import MockDocument, MockInvestigationTask
from tasks.silo_bench import (
    GENERATED_CASES,
    OFFICIAL_CASES,
    OFFICIAL_N_VALUES,
    SiloBenchCase,
    SiloBenchTask,
    compute_silo_metrics,
    download_silo_bench_case,
    generate_silo_bench_case,
    normalize_silo_value,
)

__all__ = [
    "GENERATED_CASES",
    "OFFICIAL_CASES",
    "OFFICIAL_N_VALUES",
    "ContradictionAuditTask",
    "MockDocument",
    "MockInvestigationTask",
    "SiloBenchCase",
    "SiloBenchTask",
    "compute_silo_metrics",
    "download_silo_bench_case",
    "generate_silo_bench_case",
    "normalize_silo_value",
]
