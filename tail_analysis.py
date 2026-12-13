"""Public interface for A5 tail diagnostics.

Example: e, q, cut, near = tail([1, 2, 3], 0.2).
The returned q is the canonical dual tail distribution.
"""
from multihorizon_risk import tail, risk
__all__ = ['tail', 'risk']
