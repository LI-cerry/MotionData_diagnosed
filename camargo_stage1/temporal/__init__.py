"""Stage 4.3 full-sequence temporal quality assessment package."""

from .config import DiagnosticConfig, default_config
from .metrics import (
    ChannelStats,
    TemporalMetricsBundle,
    TimeAxisAudit,
    audit_time_axis,
    compare_with_continuity_npz,
    compute_temporal_metrics,
    robust_stats,
)

__all__ = [
    "ChannelStats",
    "DiagnosticConfig",
    "TemporalMetricsBundle",
    "TimeAxisAudit",
    "audit_time_axis",
    "compare_with_continuity_npz",
    "compute_temporal_metrics",
    "default_config",
    "robust_stats",
]
