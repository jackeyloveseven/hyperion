"""
Hyperion Models: Klein 9B Attention Hooks
=========================================
Monkey-patches DiffSynth-Studio's Flux2DiT attention so Hyperion can cache style
K/V activations and optionally inject them during denoising.

DiffSynth-Studio changed the Flux2 attention interface between revisions:

* Early 2.0 revisions dispatch attention through ``attn.processor(...)``; both
  ``Flux2Attention`` and ``Flux2ParallelSelfAttention`` expose a ``processor``
  attribute.
* Current revisions removed ``processor`` and implement attention directly in
  ``Flux2Attention.forward`` / ``Flux2ParallelSelfAttention.forward``.

Both layouts are supported. Single-stream attention always uses DiffSynth's
fused ``to_qkv_mlp_proj`` projection (it never exposes a separate ``to_qkv``).
"""

import types
from typing import Any, Callable, Optional, Tuple

import torch
import torch.nn.functional as F

from hyperion.models.hooks import AttentionCache, AttentionController


def _flux2_helpers():
    """Imports the Flux2 helpers from whichever DiffSynth revision is installed."""
    from diffsynth.models.flux2_dit import _get_qkv_projections, apply_rotary_emb

    return _get_qkv_projections, apply_rotary_emb


def _maybe_inject(
    controller: AttentionController,
    cache: AttentionCache,
    q_t: torch.Tensor,
    k_t: torch.Tensor,
    v_t: torch.Tensor,
    attn_out_t: torch.Tensor,
    txt_len: int,
) -> torch.Tensor:
    """Applies inject / V-Shuffle blending or caches the layer activations."""
    if controller.cur_self_layer in controller.self_layers:
        if (
            controller.mode in ("inject", "vshuffle")
            and controller.inject_idx < len(controller.inject_ref_k)
        ):
            ref_k = controller.inject_ref_k[controller.inject_idx].to(
                q_t.device, dtype=q_t.dtype
            )
            ref_v = controller.inject_ref_v[controller.inject_idx].to(
                q_t.device, dtype=q_t.dtype
            )
            if controller.mode == "vshuffle":
                perm = torch.randperm(ref_v.shape[2], device=ref_v.device)
                ref_v = ref_v.index_select(2, perm)
            beta = controller.inject_beta
            tl = txt_len if txt_len > 0 else controller.txt_len
            q_img = q_t[:, :, tl:, :]
            ref_out = F.scaled_dot_product_attention(q_img, ref_k, ref_v)
            blended = (1.0 - beta) * attn_out_t[:, :, tl:, :] + beta * ref_out
            attn_out_t = attn_out_t.clone()
            attn_out_t[:, :, tl:, :] = blended
            controller.inject_idx += 1
        else:
            cache.add(q_t, k_t, v_t, attn_out_t)

    controller.cur_self_layer += 1
    return attn_out_t


def _run_double(
    attn: Any,
    hidden_states: torch.Tensor,
    encoder_hidden_states: Optional[torch.Tensor],
    image_rotary_emb: Optional[torch.Tensor],
    controller: AttentionController,
    cache: AttentionCache,
) -> Any:
    """Double-stream Flux2 attention with Hyperion caching/injection."""
    _get_qkv_projections, apply_rotary_emb = _flux2_helpers()

    query, key, value, enc_q, enc_k, enc_v = _get_qkv_projections(
        attn, hidden_states, encoder_hidden_states
    )

    query = query.unflatten(-1, (attn.heads, -1))
    key = key.unflatten(-1, (attn.heads, -1))
    value = value.unflatten(-1, (attn.heads, -1))
    query = attn.norm_q(query)
    key = attn.norm_k(key)

    txt_len = 0
    if getattr(attn, "added_kv_proj_dim", None) is not None and encoder_hidden_states is not None:
        enc_q = enc_q.unflatten(-1, (attn.heads, -1))
        enc_k = enc_k.unflatten(-1, (attn.heads, -1))
        enc_v = enc_v.unflatten(-1, (attn.heads, -1))
        enc_q = attn.norm_added_q(enc_q)
        enc_k = attn.norm_added_k(enc_k)
        txt_len = encoder_hidden_states.shape[1]
        controller.txt_len = txt_len
        query = torch.cat([enc_q, query], dim=1)
        key = torch.cat([enc_k, key], dim=1)
        value = torch.cat([enc_v, value], dim=1)

    if image_rotary_emb is not None:
        query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
        key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)

    value_dtype = value.dtype
    query = query.to(value_dtype)
    key = key.to(value_dtype)

    # [B, S, H, D] -> [B, H, S, D] for Hyperion's loss and SDPA
    q_t = query.transpose(1, 2)
    k_t = key.transpose(1, 2)
    v_t = value.transpose(1, 2)
    attn_out_t = F.scaled_dot_product_attention(q_t, k_t, v_t)
    attn_out_t = _maybe_inject(controller, cache, q_t, k_t, v_t, attn_out_t, txt_len)

    head_dim = getattr(attn, "head_dim", attn.inner_dim // attn.heads)
    batch_size = hidden_states.shape[0]
    attn_output = attn_out_t.transpose(1, 2).reshape(
        batch_size, -1, attn.heads * head_dim
    )

    if encoder_hidden_states is not None:
        img_out = attn_output[:, txt_len:, :]
        txt_out = attn_output[:, :txt_len, :]
        img_out = attn.to_out[0](img_out)
        img_out = attn.to_out[1](img_out)
        txt_out = attn.to_add_out(txt_out)
        return img_out, txt_out

    attn_output = attn.to_out[0](attn_output)
    attn_output = attn.to_out[1](attn_output)
    return attn_output


def _run_single(
    attn: Any,
    hidden_states: torch.Tensor,
    image_rotary_emb: Optional[torch.Tensor],
    controller: AttentionController,
    cache: AttentionCache,
) -> torch.Tensor:
    """Single-stream Flux2 attention with Hyperion caching/injection."""
    from diffsynth.models.flux2_dit import apply_rotary_emb

    fused = attn.to_qkv_mlp_proj(hidden_states)
    qkv, mlp_hidden_states = torch.split(
        fused,
        [3 * attn.inner_dim, attn.mlp_hidden_dim * attn.mlp_mult_factor],
        dim=-1,
    )
    query, key, value = qkv.chunk(3, dim=-1)

    query = query.unflatten(-1, (attn.heads, -1))
    key = key.unflatten(-1, (attn.heads, -1))
    value = value.unflatten(-1, (attn.heads, -1))
    query = attn.norm_q(query)
    key = attn.norm_k(key)

    if image_rotary_emb is not None:
        query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
        key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)

    value_dtype = value.dtype
    query = query.to(value_dtype)
    key = key.to(value_dtype)

    q_t = query.transpose(1, 2)
    k_t = key.transpose(1, 2)
    v_t = value.transpose(1, 2)
    attn_out_t = F.scaled_dot_product_attention(q_t, k_t, v_t)
    attn_out_t = _maybe_inject(
        controller, cache, q_t, k_t, v_t, attn_out_t, controller.txt_len
    )

    attn_output = attn_out_t.transpose(1, 2).flatten(2, 3).to(query.dtype)
    mlp_hidden_states = attn.mlp_act_fn(mlp_hidden_states)
    return attn.to_out(torch.cat([attn_output, mlp_hidden_states], dim=-1))


class _DoubleProcessor:
    """Processor replacement for DiffSynth revisions that expose ``attn.processor``."""

    def __init__(self, controller: AttentionController, cache: AttentionCache):
        self.controller = controller
        self.cache = cache

    def __call__(
        self,
        attn: Any,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        image_rotary_emb: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> Any:
        return _run_double(
            attn, hidden_states, encoder_hidden_states, image_rotary_emb,
            self.controller, self.cache,
        )


class _SingleProcessor:
    """Processor replacement for DiffSynth revisions that expose ``attn.processor``."""

    def __init__(self, controller: AttentionController, cache: AttentionCache):
        self.controller = controller
        self.cache = cache

    def __call__(
        self,
        attn: Any,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        image_rotary_emb: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        return _run_single(
            attn, hidden_states, image_rotary_emb, self.controller, self.cache
        )


def _double_forward(
    controller: AttentionController, cache: AttentionCache
) -> Callable:
    def forward(
        self: Any,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        image_rotary_emb: Optional[torch.Tensor] = None,
        kv_cache: Any = None,
        **kwargs: Any,
    ) -> Any:
        if kv_cache is not None:
            raise NotImplementedError(
                "Hyperion's Klein 9B hooks do not support DiffSynth kv_cache attention."
            )
        return _run_double(
            self, hidden_states, encoder_hidden_states, image_rotary_emb,
            controller, cache,
        )

    return forward


def _single_forward(
    controller: AttentionController, cache: AttentionCache
) -> Callable:
    def forward(
        self: Any,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        image_rotary_emb: Optional[torch.Tensor] = None,
        kv_cache: Any = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if kv_cache is not None:
            raise NotImplementedError(
                "Hyperion's Klein 9B hooks do not support DiffSynth kv_cache attention."
            )
        return _run_single(self, hidden_states, image_rotary_emb, controller, cache)

    return forward


def register_klein9b_attention_hooks(
    dit_model: torch.nn.Module,
    controller: AttentionController,
    cache: AttentionCache,
) -> Tuple[int, int]:
    """
    Hooks Flux2DiT attention layers for Hyperion style transfer.

    Supports both DiffSynth-Studio Flux2 interfaces:
    - ``attn.processor`` callables (early 2.0 revisions),
    - direct ``attn.forward`` implementations (current revisions).

    Args:
        dit_model: Flux2DiT model instance.
        controller: AttentionController controlling layer routing/injection.
        cache: AttentionCache receiving Q/K/V/output activations.

    Returns:
        ``(patched_double, patched_single)`` block counts.
    """
    patched_double = 0
    patched_single = 0

    for block in getattr(dit_model, "transformer_blocks", []) or []:
        attn = getattr(block, "attn", None)
        if attn is None:
            continue
        if getattr(attn, "processor", None) is not None:
            attn.processor = _DoubleProcessor(controller, cache)
        else:
            attn.forward = types.MethodType(_double_forward(controller, cache), attn)
        patched_double += 1

    for block in getattr(dit_model, "single_transformer_blocks", []) or []:
        attn = getattr(block, "attn", None)
        if attn is None:
            continue
        if getattr(attn, "processor", None) is not None:
            attn.processor = _SingleProcessor(controller, cache)
        else:
            attn.forward = types.MethodType(_single_forward(controller, cache), attn)
        patched_single += 1

    if patched_double + patched_single == 0:
        raise RuntimeError(
            "No Flux2 attention blocks found. Expected dit_model.transformer_blocks "
            "and/or dit_model.single_transformer_blocks from DiffSynth-Studio Flux2DiT."
        )

    return patched_double, patched_single
