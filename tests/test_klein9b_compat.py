"""
DiffSynth-Studio Flux2 attention API compatibility tests.

Covers the two layouts seen in the wild:
- early 2.0 revisions: ``attn.processor`` is replaced and called by ``forward``;
- current revisions: no ``processor``; ``attn.forward`` is replaced directly.

Single-stream attention must use the fused ``to_qkv_mlp_proj`` projection in both.
"""

import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F

from hyperion.models.hooks import AttentionCache, AttentionController
from hyperion.models.klein9b import register_klein9b_attention_hooks


def _fake_qkv(attn, hidden_states, encoder_hidden_states=None):
    query = attn.to_q(hidden_states)
    key = attn.to_k(hidden_states)
    value = attn.to_v(hidden_states)

    enc_q = enc_k = enc_v = None
    if encoder_hidden_states is not None and attn.added_kv_proj_dim is not None:
        enc_q = attn.add_q_proj(encoder_hidden_states)
        enc_k = attn.add_k_proj(encoder_hidden_states)
        enc_v = attn.add_v_proj(encoder_hidden_states)
    return query, key, value, enc_q, enc_k, enc_v


def _fake_rope(x, image_rotary_emb, sequence_dim=1):
    return x


class _SwiGLU(nn.Module):
    def forward(self, x):
        a, b = x.chunk(2, dim=-1)
        return F.silu(a) * b


class FakeDoubleAttention(nn.Module):
    """Flux2Attention shape: 2 heads x 4 dim, with added text projections."""

    def __init__(self, with_processor: bool):
        super().__init__()
        self.heads = 2
        self.head_dim = 4
        self.inner_dim = 8
        self.added_kv_proj_dim = 8

        self.to_q = nn.Linear(8, 8)
        self.to_k = nn.Linear(8, 8)
        self.to_v = nn.Linear(8, 8)
        self.add_q_proj = nn.Linear(8, 8)
        self.add_k_proj = nn.Linear(8, 8)
        self.add_v_proj = nn.Linear(8, 8)
        self.norm_q = nn.Identity()
        self.norm_k = nn.Identity()
        self.norm_added_q = nn.Identity()
        self.norm_added_k = nn.Identity()
        self.to_out = nn.ModuleList([nn.Linear(8, 8), nn.Identity()])
        self.to_add_out = nn.Linear(8, 8)

        if with_processor:
            self.processor = object()  # non-None marker; replaced by the hook

    def forward(
        self,
        hidden_states,
        encoder_hidden_states=None,
        attention_mask=None,
        image_rotary_emb=None,
        **kwargs,
    ):
        return self.processor(
            self, hidden_states, encoder_hidden_states,
            attention_mask, image_rotary_emb, **kwargs,
        )


class FakeSingleAttention(nn.Module):
    """Flux2ParallelSelfAttention shape: fused QKV + MLP projection."""

    def __init__(self, with_processor: bool):
        super().__init__()
        self.heads = 2
        self.head_dim = 4
        self.inner_dim = 8
        self.mlp_hidden_dim = 16
        self.mlp_mult_factor = 2

        self.to_qkv_mlp_proj = nn.Linear(8, 3 * 8 + 16 * 2)
        self.mlp_act_fn = _SwiGLU()
        self.norm_q = nn.Identity()
        self.norm_k = nn.Identity()
        self.to_out = nn.Linear(8 + 16, 8)

        if with_processor:
            self.processor = object()

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        image_rotary_emb=None,
        **kwargs,
    ):
        return self.processor(
            self, hidden_states, attention_mask, image_rotary_emb, **kwargs
        )


class TestKlein9bCompat(unittest.TestCase):
    def setUp(self):
        flux2 = types.ModuleType("diffsynth.models.flux2_dit")
        flux2._get_qkv_projections = _fake_qkv
        flux2.apply_rotary_emb = _fake_rope
        diffsynth = types.ModuleType("diffsynth")
        diffsynth.__path__ = []
        models = types.ModuleType("diffsynth.models")
        models.__path__ = []
        self._modules = patch.dict(sys.modules, {
            "diffsynth": diffsynth,
            "diffsynth.models": models,
            "diffsynth.models.flux2_dit": flux2,
        })
        self._modules.start()

        self.cache = AttentionCache()
        self.controller = AttentionController(self_layers=(0, 1))

    def tearDown(self):
        self._modules.stop()

    def _dit(self, double=(), single=()):
        return SimpleNamespace(
            transformer_blocks=[SimpleNamespace(attn=a) for a in double],
            single_transformer_blocks=[SimpleNamespace(attn=a) for a in single],
        )

    def test_legacy_processor_layout(self):
        double = FakeDoubleAttention(with_processor=True)
        single = FakeSingleAttention(with_processor=True)
        counts = register_klein9b_attention_hooks(
            self._dit([double], [single]), self.controller, self.cache
        )
        self.assertEqual(counts, (1, 1))
        self.assertTrue(callable(double.processor))

        out_img, out_txt = double(torch.randn(1, 5, 8), torch.randn(1, 3, 8))
        self.assertEqual(out_img.shape, (1, 5, 8))
        self.assertEqual(out_txt.shape, (1, 3, 8))
        self.assertEqual(len(self.cache.q), 1)
        self.assertEqual(self.cache.q[0].shape, (1, 2, 8, 4))  # B,H,S,D

        self.controller.step()
        self.cache.clear()
        out_single = single(torch.randn(1, 5, 8))
        self.assertEqual(out_single.shape, (1, 5, 8))
        self.assertEqual(len(self.cache.q), 1)
        self.assertEqual(self.cache.q[0].shape, (1, 2, 5, 4))

    def test_current_forward_layout(self):
        double = FakeDoubleAttention(with_processor=False)
        single = FakeSingleAttention(with_processor=False)
        counts = register_klein9b_attention_hooks(
            self._dit([double], [single]), self.controller, self.cache
        )
        self.assertEqual(counts, (1, 1))

        out_img, out_txt = double(torch.randn(1, 5, 8), torch.randn(1, 3, 8))
        self.assertEqual(out_img.shape, (1, 5, 8))
        self.assertEqual(out_txt.shape, (1, 3, 8))
        self.assertEqual(len(self.cache.q), 1)

        self.controller.step()
        self.cache.clear()
        out_single = single(torch.randn(1, 5, 8))
        self.assertEqual(out_single.shape, (1, 5, 8))
        self.assertEqual(len(self.cache.q), 1)

    def test_injection_skips_cache(self):
        double = FakeDoubleAttention(with_processor=True)
        register_klein9b_attention_hooks(
            self._dit([double]), self.controller, self.cache
        )
        ref_k = torch.randn(1, 2, 5, 4)
        ref_v = torch.randn(1, 2, 5, 4)
        self.controller.set_inject([ref_k], [ref_v], beta=0.5)

        out_img = double(torch.randn(1, 5, 8))
        self.assertEqual(out_img.shape, (1, 5, 8))
        self.assertEqual(self.controller.inject_idx, 1)
        self.assertEqual(self.cache.q, [])

    def test_missing_blocks_raise(self):
        with self.assertRaises(RuntimeError):
            register_klein9b_attention_hooks(
                SimpleNamespace(), self.controller, self.cache
            )


if __name__ == "__main__":
    unittest.main()
