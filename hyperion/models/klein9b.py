"""
Hyperion Models: Klein 9B Attention Hooks
=========================================
Implements attention monkey-patching for DiffSynth-Studio's Flux2DiT architecture
(the primary backbone model used throughout the IEEE TPAMI paper).
"""

from typing import Any, Callable, Dict, Optional
import torch
import torch.nn.functional as F
from hyperion.models.hooks import AttentionCache, AttentionController


def register_klein9b_attention_hooks(
    dit_model: torch.nn.Module,
    controller: AttentionController,
    cache: AttentionCache,
) -> None:
    """
    Hooks self-attention layers in DiffSynth's Flux2DiT (Klein 9B).

    DiffSynth uses [B, S, H, D] attention tensors; this hook converts to [B, H, S, D]
    for scaled dot-product attention and caches activations for active layers.

    Args:
        dit_model: Flux2DiT model instance.
        controller: AttentionController instance.
        cache: AttentionCache instance to receive layer activations.
    """

    def make_double_hook(original_processor: Callable) -> Callable:
        def hooked_processor(
            attn: Any,
            hidden_states: torch.Tensor,
            encoder_hidden_states: Optional[torch.Tensor] = None,
            attention_mask: Optional[torch.Tensor] = None,
            image_rotary_emb: Optional[torch.Tensor] = None,
            **kwargs,
        ):
            from diffsynth.models.flux2_dit import _get_qkv_projections, apply_rotary_emb

            query, key, value, eq, ek, ev = _get_qkv_projections(
                attn, hidden_states, encoder_hidden_states
            )
            query = query.unflatten(-1, (attn.heads, -1))
            key = key.unflatten(-1, (attn.heads, -1))
            value = value.unflatten(-1, (attn.heads, -1))
            query = attn.norm_q(query)
            key = attn.norm_k(key)

            txt_len = 0
            if attn.added_kv_proj_dim is not None and encoder_hidden_states is not None:
                eq = eq.unflatten(-1, (attn.heads, -1))
                ek = ek.unflatten(-1, (attn.heads, -1))
                ev = ev.unflatten(-1, (attn.heads, -1))
                eq = attn.norm_added_q(eq)
                ek = attn.norm_added_k(ek)
                txt_len = encoder_hidden_states.shape[1]
                controller.txt_len = txt_len
                query = torch.cat([eq, query], dim=1)
                key = torch.cat([ek, key], dim=1)
                value = torch.cat([ev, value], dim=1)

            if image_rotary_emb is not None:
                query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
                key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)

            query = query.to(hidden_states.dtype)
            key = key.to(hidden_states.dtype)
            value = value.to(hidden_states.dtype)

            # [B, S, H, D] -> [B, H, S, D]
            q_t = query.transpose(1, 2)
            k_t = key.transpose(1, 2)
            v_t = value.transpose(1, 2)

            attn_out_t = F.scaled_dot_product_attention(q_t, k_t, v_t)

            if controller.cur_self_layer in controller.self_layers:
                if controller.mode in ("inject", "vshuffle") and controller.inject_idx < len(controller.inject_ref_k):
                    ref_k = controller.inject_ref_k[controller.inject_idx].to(q_t.device, dtype=q_t.dtype)
                    ref_v = controller.inject_ref_v[controller.inject_idx].to(q_t.device, dtype=q_t.dtype)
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

            # Convert back to [B, S, H*D]
            batch_size = hidden_states.shape[0]
            attn_output = attn_out_t.transpose(1, 2).reshape(batch_size, -1, attn.heads * attn.head_dim)

            if encoder_hidden_states is not None:
                img_out = attn_output[:, txt_len:, :]
                txt_out = attn_output[:, :txt_len, :]
                img_out = attn.to_out[0](img_out)
                img_out = attn.to_out[1](img_out)
                txt_out = attn.to_add_out(txt_out)
                return img_out, txt_out

            return attn.to_out(attn_output)

        return hooked_processor

    def make_single_hook(original_processor: Callable) -> Callable:
        def hooked_processor(
            attn: Any,
            hidden_states: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            image_rotary_emb: Optional[torch.Tensor] = None,
            **kwargs,
        ):
            from diffsynth.models.flux2_dit import apply_rotary_emb

            qkv = attn.to_qkv(hidden_states)
            qkv = qkv.unflatten(-1, (3, attn.heads, -1))
            query, key, value = qkv.unbind(dim=-3)
            query = attn.norm_q(query)
            key = attn.norm_k(key)

            if image_rotary_emb is not None:
                query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
                key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)

            query = query.to(hidden_states.dtype)
            key = key.to(hidden_states.dtype)
            value = value.to(hidden_states.dtype)

            q_t = query.transpose(1, 2)
            k_t = key.transpose(1, 2)
            v_t = value.transpose(1, 2)

            attn_out_t = F.scaled_dot_product_attention(q_t, k_t, v_t)

            if controller.cur_self_layer in controller.self_layers:
                if controller.mode in ("inject", "vshuffle") and controller.inject_idx < len(controller.inject_ref_k):
                    ref_k = controller.inject_ref_k[controller.inject_idx].to(q_t.device, dtype=q_t.dtype)
                    ref_v = controller.inject_ref_v[controller.inject_idx].to(q_t.device, dtype=q_t.dtype)
                    if controller.mode == "vshuffle":
                        perm = torch.randperm(ref_v.shape[2], device=ref_v.device)
                        ref_v = ref_v.index_select(2, perm)
                    beta = controller.inject_beta
                    tl = controller.txt_len
                    q_img = q_t[:, :, tl:, :]
                    ref_out = F.scaled_dot_product_attention(q_img, ref_k, ref_v)
                    blended = (1.0 - beta) * attn_out_t[:, :, tl:, :] + beta * ref_out
                    attn_out_t = attn_out_t.clone()
                    attn_out_t[:, :, tl:, :] = blended
                    controller.inject_idx += 1
                else:
                    cache.add(q_t, k_t, v_t, attn_out_t)

            controller.cur_self_layer += 1

            attn_output = attn_out_t.transpose(1, 2).flatten(2, 3).to(query.dtype)
            mlp_hs = attn.to_mlp(hidden_states)
            mlp_hs = attn.mlp_act_fn(mlp_hs)
            return attn.to_out(torch.cat([attn_output, mlp_hs], dim=-1))

        return hooked_processor

    if hasattr(dit_model, "transformer_blocks"):
        for block in dit_model.transformer_blocks:
            block.attn.processor = make_double_hook(block.attn.processor)
    if hasattr(dit_model, "single_transformer_blocks"):
        for block in dit_model.single_transformer_blocks:
            block.attn.processor = make_single_hook(block.attn.processor)
