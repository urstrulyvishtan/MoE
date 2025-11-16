"""Utility functions."""

from .metrics import (
    compute_expert_utilization,
    compute_routing_entropy,
    compute_load_variance,
    compute_expert_metrics,
)

from .memory_utils import (
    get_memory_usage,
    check_memory_limit,
    clear_cache,
    get_device_and_dtype,
    estimate_model_size,
)

from .mps_utils import (
    enable_mps_fallback,
    get_mps_device_info,
    optimize_for_mps,
    mps_synchronize,
    clear_mps_cache,
)

__all__ = [
    "compute_expert_utilization",
    "compute_routing_entropy",
    "compute_load_variance",
    "compute_expert_metrics",
    "get_memory_usage",
    "check_memory_limit",
    "clear_cache",
    "get_device_and_dtype",
    "estimate_model_size",
    "enable_mps_fallback",
    "get_mps_device_info",
    "optimize_for_mps",
    "mps_synchronize",
    "clear_mps_cache",
]

