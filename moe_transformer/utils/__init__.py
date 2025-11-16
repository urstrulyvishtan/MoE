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
]

