"""
Hyperion Models Package
=======================
Exposes attention caching, runtime controllers, and MM-DiT model hooks:
- AttentionCache, AttentionController
- register_klein9b_attention_hooks
- register_flux_attention_hooks
"""

from hyperion.models.hooks import AttentionCache, AttentionController
from hyperion.models.klein9b import register_klein9b_attention_hooks
from hyperion.models.flux import register_flux_attention_hooks

__all__ = [
    "AttentionCache",
    "AttentionController",
    "register_klein9b_attention_hooks",
    "register_flux_attention_hooks",
]
