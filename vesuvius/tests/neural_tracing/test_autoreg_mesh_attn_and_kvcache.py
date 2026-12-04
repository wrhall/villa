from __future__ import annotations

import math
import unittest

import numpy as np
import torch

from vesuvius.models.build.pretrained_backbones.rope import (
    MixedRopePositionEmbedding,
    apply_rotary_embedding,
)
from vesuvius.neural_tracing.autoreg_mesh.infer import infer_autoreg_mesh
from vesuvius.neural_tracing.autoreg_mesh.model import (
    AutoregMeshModel,
    CrossAttention,
    RotarySelfAttention,
    _batched_rope_from_coords,
)
from vesuvius.neural_tracing.autoreg_mesh.serialization import serialize_split_conditioning_example


def _make_cached_token_config(
    *,
    coarse_prediction_mode: str = "joint_pointer",
    cross_attention_use_rope: bool = True,
) -> dict:
    return {
        "dinov2_backbone": None,
        "input_shape": [16, 16, 16],
        "patch_size": [8, 8, 8],
        "offset_num_bins": [4, 4, 4],
        "decoder_dim": 96,
        "decoder_depth": 2,
        "decoder_num_heads": 4,
        "cross_attention_every_n_blocks": 1,
        "cross_attention_use_rope": cross_attention_use_rope,
        "coarse_prediction_mode": coarse_prediction_mode,
        "frontier_band_width": 4,
        "batch_size": 1,
        "num_workers": 0,
        "val_num_workers": 0,
        "num_steps": 2,
        "val_fraction": 0.0,
        "val_batches_per_log": 1,
        "optimizer": {"name": "adamw", "learning_rate": 1e-3, "weight_decay": 0.0},
        "log_frequency": 1,
        "ckpt_frequency": 1,
        "save_final_checkpoint": False,
    }


def _make_sample(direction: str = "left", *, decoder_dim: int = 96) -> dict:
    rows, cols = 3, 4
    row_grid, col_grid = np.meshgrid(
        np.arange(rows, dtype=np.float32),
        np.arange(cols, dtype=np.float32),
        indexing="ij",
    )
    full = np.stack(
        [4.0 + row_grid * 0.5 + col_grid * 0.25, 2.0 + row_grid * 2.0, 3.0 + col_grid * 2.0],
        axis=-1,
    ).astype(np.float32)
    cond, masked = full[:, :2], full[:, 2:]
    serialized = serialize_split_conditioning_example(
        cond_zyxs_local=cond,
        masked_zyxs_local=masked,
        direction=direction,
        volume_shape=(16, 16, 16),
        patch_size=(8, 8, 8),
        offset_num_bins=(4, 4, 4),
        frontier_band_width=4,
    )
    vol_tokens = torch.linspace(-1.0, 1.0, steps=8 * decoder_dim, dtype=torch.float32).reshape(8, decoder_dim)
    return {
        "volume": torch.randn(1, 16, 16, 16, dtype=torch.float32),
        "vol_tokens": vol_tokens,
        "prompt_tokens": {
            "coarse_ids": torch.from_numpy(serialized["prompt_tokens"]["coarse_ids"]).to(torch.long),
            "offset_bins": torch.from_numpy(serialized["prompt_tokens"]["offset_bins"]).to(torch.long),
            "xyz": torch.from_numpy(serialized["prompt_tokens"]["xyz"]).to(torch.float32),
            "strip_positions": torch.from_numpy(serialized["prompt_tokens"]["strip_positions"]).to(torch.long),
            "strip_coords": torch.from_numpy(serialized["prompt_tokens"]["strip_coords"]).to(torch.float32),
            "valid_mask": torch.from_numpy(serialized["prompt_tokens"]["valid_mask"]).to(torch.bool),
        },
        "prompt_meta": serialized["prompt_meta"],
        "conditioning_grid_local": torch.from_numpy(serialized["conditioning_grid_local"]).to(torch.float32),
        "prompt_anchor_xyz": torch.from_numpy(serialized["prompt_anchor_xyz"]).to(torch.float32),
        "prompt_anchor_valid": torch.tensor(bool(serialized["prompt_anchor_valid"]), dtype=torch.bool),
        "prompt_grid_local": torch.from_numpy(serialized["prompt_grid_local"]).to(torch.float32),
        "target_coarse_ids": torch.from_numpy(serialized["target_coarse_ids"]).to(torch.long),
        "target_offset_bins": torch.from_numpy(serialized["target_offset_bins"]).to(torch.long),
        "target_valid_mask": torch.from_numpy(serialized["target_valid_mask"]).to(torch.bool),
        "target_stop": torch.from_numpy(serialized["target_stop"]).to(torch.float32),
        "target_xyz": torch.from_numpy(serialized["target_xyz"]).to(torch.float32),
        "target_bin_center_xyz": torch.from_numpy(serialized["target_bin_center_xyz"]).to(torch.float32),
        "target_strip_positions": torch.from_numpy(serialized["target_strip_positions"]).to(torch.long),
        "target_strip_coords": torch.from_numpy(serialized["target_strip_coords"]).to(torch.float32),
        "target_grid_local": torch.from_numpy(serialized["target_grid_local"]).to(torch.float32),
        "direction": direction,
        "direction_id": torch.tensor(serialized["direction_id"], dtype=torch.long),
        "strip_length": torch.tensor(serialized["strip_length"], dtype=torch.long),
        "num_strips": torch.tensor(serialized["num_strips"], dtype=torch.long),
        "min_corner": torch.zeros(3, dtype=torch.float32),
        "world_bbox": torch.tensor((0.0, 16.0, 0.0, 16.0, 0.0, 16.0), dtype=torch.float32),
        "target_grid_shape": torch.tensor(serialized["target_grid_shape"], dtype=torch.long),
        "wrap_metadata": {"segment_uuid": "test_left"},
    }


class AutoregMeshAttentionAndKVCacheTests(unittest.TestCase):
    def test_attention_uses_single_inv_sqrt_head_dim_scaling(self) -> None:
        torch.manual_seed(1447)
        dim, num_heads = 96, 4
        head_dim = dim // num_heads
        rope = MixedRopePositionEmbedding(head_dim, ndim=3, num_heads=num_heads, dtype=torch.float32).eval()
        self_attn = RotarySelfAttention(dim, num_heads, rope=rope, dropout=0.0).eval()
        cross_attn = CrossAttention(dim, num_heads, rope=rope, use_rope=True, dropout=0.0).eval()

        x = torch.randn(2, 6, dim)
        mem = torch.randn(2, 10, dim)
        q_coords = torch.randn(2, 6, 3)
        m_coords = torch.randn(2, 10, 3)

        with torch.no_grad():
            # Self-attention exact reference: scale ONCE by 1 / sqrt(head_dim)
            actual_self = self_attn(x, q_coords)
            qkv = self_attn.qkv(x).reshape(2, 6, 3, num_heads, head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            sin, cos = _batched_rope_from_coords(rope, q_coords)
            q_r = apply_rotary_embedding(q, (sin, cos))
            k_r = apply_rotary_embedding(k, (sin, cos))
            scores = torch.matmul(q_r, k_r.transpose(-2, -1)) / math.sqrt(head_dim)
            expected_self = self_attn.proj(torch.matmul(torch.softmax(scores, dim=-1), v).transpose(1, 2).reshape(2, 6, dim))
            torch.testing.assert_close(actual_self, expected_self, rtol=1e-5, atol=1e-5)

            # Confirm it is NOT double-scaled (1 / head_dim)
            double_scaled_scores = torch.matmul(q_r, k_r.transpose(-2, -1)) / float(head_dim)
            wrong_self = self_attn.proj(torch.matmul(torch.softmax(double_scaled_scores, dim=-1), v).transpose(1, 2).reshape(2, 6, dim))
            self.assertGreater(float((actual_self - wrong_self).abs().max()), 1e-2)

            # Cross-attention exact reference: scale ONCE by 1 / sqrt(head_dim)
            actual_cross = cross_attn(x, mem, query_coords=q_coords, memory_coords=m_coords)
            qc = cross_attn.q_proj(x).reshape(2, 6, num_heads, head_dim).transpose(1, 2)
            kc = cross_attn.k_proj(mem).reshape(2, 10, num_heads, head_dim).transpose(1, 2)
            vc = cross_attn.v_proj(mem).reshape(2, 10, num_heads, head_dim).transpose(1, 2)
            msin, mcos = _batched_rope_from_coords(rope, m_coords)
            qc_r = apply_rotary_embedding(qc, (sin, cos))
            kc_r = apply_rotary_embedding(kc, (msin, mcos))
            cscores = torch.matmul(qc_r, kc_r.transpose(-2, -1)) / math.sqrt(head_dim)
            expected_cross = cross_attn.out_proj(torch.matmul(torch.softmax(cscores, dim=-1), vc).transpose(1, 2).reshape(2, 6, dim))
            torch.testing.assert_close(actual_cross, expected_cross, rtol=1e-5, atol=1e-5)

    def test_batched_rope_vectorized_matches_per_sample_loop(self) -> None:
        torch.manual_seed(7)
        rope = MixedRopePositionEmbedding(24, ndim=3, num_heads=4, dtype=torch.float32).eval()
        coords = torch.randn(3, 17, 3)
        sin_vec, cos_vec = _batched_rope_from_coords(rope, coords)
        ref = [rope.get_embed_from_coords(c) for c in coords]
        sin_ref = torch.stack([r[0] for r in ref], dim=0)
        cos_ref = torch.stack([r[1] for r in ref], dim=0)
        torch.testing.assert_close(sin_vec, sin_ref, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(cos_vec, cos_ref, rtol=1e-5, atol=1e-6)

    def test_kv_cache_rollout_matches_uncached_rollout(self) -> None:
        for mode in ("joint_pointer", "axis_factorized"):
            for use_rope in (True, False):
                with self.subTest(mode=mode, use_rope=use_rope):
                    torch.manual_seed(123)
                    model = AutoregMeshModel(
                        _make_cached_token_config(
                            coarse_prediction_mode=mode,
                            cross_attention_use_rope=use_rope,
                        )
                    ).eval()
                    sample = _make_sample("left", decoder_dim=96)
                    res_cached = infer_autoreg_mesh(
                        model, sample, max_steps=6, stop_probability_threshold=None, greedy=True, use_kv_cache=True
                    )
                    res_uncached = infer_autoreg_mesh(
                        model, sample, max_steps=6, stop_probability_threshold=None, greedy=True, use_kv_cache=False
                    )
                    np.testing.assert_array_equal(res_cached["predicted_coarse_ids"], res_uncached["predicted_coarse_ids"])
                    np.testing.assert_array_equal(res_cached["predicted_offset_bins"], res_uncached["predicted_offset_bins"])
                    np.testing.assert_allclose(
                        res_cached["predicted_continuation_vertices_local"],
                        res_uncached["predicted_continuation_vertices_local"],
                        rtol=1e-4,
                        atol=1e-4,
                    )
                    np.testing.assert_allclose(
                        res_cached["stop_probabilities"],
                        res_uncached["stop_probabilities"],
                        rtol=1e-4,
                        atol=1e-5,
                    )

    def test_kv_cache_rollout_with_prompt_padding_mask_matches_uncached(self) -> None:
        torch.manual_seed(456)
        model = AutoregMeshModel(_make_cached_token_config()).eval()
        sample = _make_sample("left", decoder_dim=96)
        # Pad the prompt with 2 masked-out entries to verify prompt padding mask parity.
        from vesuvius.neural_tracing.autoreg_mesh.dataset import autoreg_mesh_collate

        batch = autoreg_mesh_collate([sample])
        pt = batch["prompt_tokens"]
        pad_n = 2
        pt["coarse_ids"] = torch.cat([pt["coarse_ids"], torch.full((1, pad_n), -100, dtype=torch.long)], dim=1)
        pt["offset_bins"] = torch.cat([pt["offset_bins"], torch.full((1, pad_n, 3), -100, dtype=torch.long)], dim=1)
        pt["xyz"] = torch.cat([pt["xyz"], torch.zeros((1, pad_n, 3), dtype=torch.float32)], dim=1)
        pt["strip_positions"] = torch.cat([pt["strip_positions"], torch.zeros((1, pad_n, 2), dtype=torch.long)], dim=1)
        pt["strip_coords"] = torch.cat([pt["strip_coords"], torch.zeros((1, pad_n, 2), dtype=torch.float32)], dim=1)
        pt["valid_mask"] = torch.cat([pt["valid_mask"], torch.zeros((1, pad_n), dtype=torch.bool)], dim=1)
        pt["mask"] = torch.cat([pt["mask"], torch.zeros((1, pad_n), dtype=torch.bool)], dim=1)

        res_cached = infer_autoreg_mesh(
            model, batch, max_steps=6, stop_probability_threshold=None, greedy=True, use_kv_cache=True
        )
        res_uncached = infer_autoreg_mesh(
            model, batch, max_steps=6, stop_probability_threshold=None, greedy=True, use_kv_cache=False
        )
        np.testing.assert_array_equal(res_cached["predicted_coarse_ids"], res_uncached["predicted_coarse_ids"])
        np.testing.assert_array_equal(res_cached["predicted_offset_bins"], res_uncached["predicted_offset_bins"])
        np.testing.assert_allclose(
            res_cached["predicted_continuation_vertices_local"],
            res_uncached["predicted_continuation_vertices_local"],
            rtol=1e-4,
            atol=1e-4,
        )


if __name__ == "__main__":
    unittest.main()
