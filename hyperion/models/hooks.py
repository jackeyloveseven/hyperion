"""
Hyperion Models: Attention Hooking & Controller
==============================================
Provides clean thread-safe attention caching and runtime controller protocols
for Multimodal Diffusion Transformers (MM-DiT).
"""

from typing import List, Optional, Sequence, Tuple
import torch


class AttentionCache:
    """
    Step-scoped cache for self-attention queries, keys, values, and layer outputs.
    """

    def __init__(self):
        self.q: List[torch.Tensor] = []
        self.k: List[torch.Tensor] = []
        self.v: List[torch.Tensor] = []
        self.out: List[torch.Tensor] = []

    def clear(self) -> None:
        """Clears all cached activations."""
        self.q.clear()
        self.k.clear()
        self.v.clear()
        self.out.clear()

    def add(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        """Appends activations for the current layer."""
        self.q.append(q)
        self.k.append(k)
        self.v.append(v)
        self.out.append(out)

    def get(self) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        """Returns shallow copies of cached lists."""
        return self.q.copy(), self.k.copy(), self.v.copy(), self.out.copy()


class AttentionController:
    """
    Controls dynamic layer routing and injection behaviors across denoising steps.
    """

    def __init__(self, self_layers: Sequence[int] = (12, 28)):
        if (
            isinstance(self_layers, tuple)
            and len(self_layers) == 2
            and isinstance(self_layers[0], int)
            and isinstance(self_layers[1], int)
            and self_layers[0] < self_layers[1]
        ):
            # Range format (start_layer, end_layer), matching TPAMI Table 10 (12, 28) -> layers 12..27
            self.self_layers = set(range(self_layers[0], self_layers[1]))
        else:
            self.self_layers = set(self_layers)

        self.cur_self_layer: int = 0
        self.txt_len: int = 0

        # Optional injection baseline modes
        self.mode: str = "cache"
        self.inject_ref_k: List[torch.Tensor] = []
        self.inject_ref_v: List[torch.Tensor] = []
        self.inject_beta: float = 0.0
        self.inject_idx: int = 0

    def step(self) -> None:
        """Resets the layer counter at the start of each denoising or Adam iteration."""
        self.cur_self_layer = 0
        self.inject_idx = 0

    def set_inject(
        self,
        ref_k_list: List[torch.Tensor],
        ref_v_list: List[torch.Tensor],
        beta: float = 0.5,
    ) -> None:
        """Activates attention injection mode (canonical training-free baseline)."""
        self.mode = "inject"
        self.inject_ref_k = ref_k_list
        self.inject_ref_v = ref_v_list
        self.inject_beta = beta
        self.inject_idx = 0

    def set_vshuffle(
        self,
        ref_k_list: List[torch.Tensor],
        ref_v_list: List[torch.Tensor],
        beta: float = 0.5,
    ) -> None:
        """Activates V-Shuffle baseline mode."""
        self.mode = "vshuffle"
        self.inject_ref_k = ref_k_list
        self.inject_ref_v = ref_v_list
        self.inject_beta = beta
        self.inject_idx = 0

    def reset_mode(self) -> None:
        """Resets controller back to passive caching mode."""
        self.mode = "cache"
        self.inject_ref_k = []
        self.inject_ref_v = []
        self.inject_beta = 0.0
        self.inject_idx = 0
