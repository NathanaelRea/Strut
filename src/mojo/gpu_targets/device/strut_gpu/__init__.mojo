"""Strut's GPU backend, built against the MAX GPU APIs."""

from .backend import gpu_build_enabled, require_gpu_backend
from .ldlt import GpuLdlt, GpuStartup
