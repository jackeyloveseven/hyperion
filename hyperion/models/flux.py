"""
Hyperion Models: FLUX.1 (diffusers) Attention Hooks
===================================================
Implements attention monkey-patching for Hugging Face diffusers' FluxTransformer2DModel
(FLUX.1-dev / FLUX.1-Kontext-dev).
"""

from typing import Any, Callable, Optional
import torch
import torch.nn.functional as F
from hyperion.models.hooks import AttentionCache, AttentionController


def register_flux_attention_hooks(
    transformer: torch.nn.Module,
    controller: AttentionController,
    cache: AttentionCache,
) -> None:
    """
    Hooks self-attention layers in Hugging Face diffusers' FluxTransformer2DModel.

    Args:
        transformer: FluxTransformer2DModel instance.
        controller: AttentionController instance.
        cache: AttentionCache instance to receive activations.
    """

    def attn_forward(attn_module: Any) -> Callable:
        def forward(
            hidden_states: torch.Tensor,
            encoder_hidden_states: Optional[torch.Tensor] = None,
            attention_mask: Optional[torch.Tensor] = None,
            image_rotary_emb: Optional[torch.Tensor] = None,
            *args,
            **kwargs,
        ):
            batch_size = hidden_states.shape[0] if encoder_hidden_states is None else encoder_hidden_states.shape[0]

            query = attn_module.to_q(hidden_states)
            key = attn_module.to_k(hidden_states)
            value = attn_module.to_v(hidden_states)

            inner_dim = key.shape[-1]
            head_dim = inner_dim // attn_module.heads
            query = query.view(batch_size, -1, attn_module.heads, head_dim).transpose(1, 2)
            key = key.view(batch_size, -1, attn_module.heads, head_dim).transpose(1, 2)
            value = value.view(batch_size, -1, attn_module.heads, head_dim).transpose(1, 2)

            if getattr(attn_module, "norm_q", None) is not None:
                query = attn_module.norm_q(query)
            if getattr(attn_module, "norm_k", None) is not None:
                key = attn_module.norm_k(key)

            txt_len = 0
            if encoder_hidden_states is not None and hasattr(attn_module, "add_q_proj"):
                txt_len = encoder_hidden_states.shape[1]
                controller.txt_len = txt_len
                e_q = attn_module.add_q_proj(encoder_hidden_states).view(batch_size, -1, attn_module.heads, head_dim).transpose(1, 2)
                e_k = attn_module.add_k_proj(encoder_hidden_states).view(batch_size, -1, attn_module.heads, head_dim).transpose(1, 2)
                e_v = attn_module.add_v_proj(encoder_hidden_states).view(batch_size, -1, attn_module.heads, head_dim).transpose(1, 2)

                if getattr(attn_module, "norm_added_q", None) is not None:
                    e_q = attn_module.norm_added_q(e_q)
                if getattr(attn_module, "norm_added_k", None) is not None:
                    e_k = attn_module.norm_added_k(e_k)

                query = torch.cat([e_q, query], dim=2)
                key = torch.cat([e_k, key], dim=2)
                value = torch.cat([e_v, value], dim=2)

            if image_rotary_emb is not None:
                try:
                    from diffusers.models.embeddings import apply_rotary_emb
                    query = apply_rotary_emb(query, image_rotary_emb)
                    key = apply_rotary_emb(key, image_rotary_emb)
                except Exception:
                    pass

            attn_output = F.scaled_dot_product_attention(query, key, value, dropout_p=0.0, is_causal=False)

            if controller.cur_self_layer in controller.self_layers:
                if controller.mode in ("inject", "vshuffle") and controller.inject_idx < len(controller.inject_ref_k):
                    ref_k = controller.inject_ref_k[controller.inject_idx].to(query.device, dtype=query.dtype)
                    ref_v = controller.inject_ref_v[controller.inject_idx].to(query.device, dtype=query.dtype)
                    if controller.mode == "vshuffle":
                        perm = torch.randperm(ref_v.shape[2], device=ref_v.device)
                        ref_v = ref_v.index_select(2, perm)
                    beta = controller.inject_beta
                    tl = txt_len if txt_len > 0 else controller.txt_len
                    q_img = query[:, :, tl:, :]
                    ref_out = F.scaled_dot_product_attention(q_img, ref_k, ref_v)
                    blended = (1.0 - beta) * attn_output[:, :, tl:, :] + beta * ref_out
                    attn_output = attn_output.clone()
                    attn_output[:, :, tl:, :] = blended
                    controller.inject_idx += 1
                else:
                    cache.add(query, key, value, attn_output)

            controller.cur_self_layer += 1
            attn_output = attn_output.transpose(1, 2).reshape(batch_size, -1, attn_module.heads * head_dim).to(query.dtype)

            if encoder_hidden_states is not None and hasattr(attn_module, "to_add_out"):
                img_out = attn_output[:, txt_len:, :]
                txt_out = attn_output[:, :txt_len, :]
                img_out = attn_module.to_out[0](img_out)
                img_out = attn_module.to_out[1](img_out)
                txt_out = attn_module.to_add_out(txt_out)
                return img_out, txt_out

            return attn_module.to_out(attn_output)

        return forward

    def patch_submodules(net: torch.nn.Module) -> None:
        if net.__class__.__name__ == "FluxAttention":
            net.forward = attn_forward(net)
        for subnet in net.children():
            patch_submodules(subnet)

    patch_submodules(transformer)
