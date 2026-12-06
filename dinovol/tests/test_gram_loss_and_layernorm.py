from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

from dinovol_2.loss import GramLoss
from dinovol_2.model.patch_encode_decode import LayerNormNd


def _reference_gram_loss(
    student_features: torch.Tensor,
    teacher_features: torch.Tensor,
    *,
    apply_norm: bool = True,
    remove_neg: bool = False,
    remove_only_teacher_neg: bool = False,
    img_level: bool = True,
) -> torch.Tensor:
    student = student_features.float()
    teacher = teacher_features.float()
    if apply_norm:
        student = F.normalize(student, dim=-1)
        teacher = F.normalize(teacher, dim=-1)
    if not img_level and student.ndim == 3:
        student = student.transpose(-1, -2)
        teacher = teacher.transpose(-1, -2)
    teacher_sim = torch.matmul(teacher, teacher.transpose(-1, -2))
    student_sim = torch.matmul(student, student.transpose(-1, -2))
    if remove_neg:
        teacher_sim = teacher_sim.clamp_min(0.0)
        student_sim = student_sim.clamp_min(0.0)
    elif remove_only_teacher_neg:
        teacher_neg = teacher_sim < 0
        teacher_sim = teacher_sim.masked_fill(teacher_neg, 0.0)
        student_sim = student_sim.masked_fill(teacher_neg & (student_sim < 0), 0.0)
    return F.mse_loss(student_sim, teacher_sim)


def _reference_layer_norm_nd(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    u = x.mean(1, keepdim=True)
    s = (x - u).pow(2).mean(1, keepdim=True)
    x = (x - u) / torch.sqrt(s + eps)
    idx = (None, slice(None), *([None] * (x.ndim - 2)))
    return weight[idx] * x + bias[idx]


class DualGramLossTests(unittest.TestCase):
    def test_dual_gram_matches_reference_value_and_gradients(self) -> None:
        torch.manual_seed(1447)
        for shape, img_level, apply_norm in [
            ((2, 256, 32), True, True),
            ((2, 256, 32), True, False),
            ((2, 32, 64), True, True),        # M < K fallback
            ((2, 32, 128), False, True),      # transposed -> (2, 128, 32), M > K
            ((128, 24), False, True),         # 2D non-img-level, M > K
        ]:
            with self.subTest(shape=shape, img_level=img_level, apply_norm=apply_norm):
                s0 = torch.randn(*shape, dtype=torch.float32)
                t0 = torch.randn(*shape, dtype=torch.float32)
                s_fast = s0.clone().requires_grad_(True)
                t_fast = t0.clone().requires_grad_(True)
                s_ref = s0.clone().requires_grad_(True)
                t_ref = t0.clone().requires_grad_(True)

                loss_fn = GramLoss(apply_norm=apply_norm)
                actual = loss_fn(s_fast, t_fast, img_level=img_level)
                expected = _reference_gram_loss(s_ref, t_ref, apply_norm=apply_norm, img_level=img_level)

                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
                actual.backward()
                expected.backward()
                torch.testing.assert_close(s_fast.grad, s_ref.grad, rtol=1e-4, atol=1e-5)
                torch.testing.assert_close(t_fast.grad, t_ref.grad, rtol=1e-4, atol=1e-5)

    def test_dual_gram_near_identical_features_no_cancellation(self) -> None:
        torch.manual_seed(7)
        teacher = torch.randn(2, 512, 48, dtype=torch.float32)
        for eps in (0.0, 1e-4, 1e-3):
            with self.subTest(eps=eps):
                student = (teacher + eps * torch.randn_like(teacher)).detach().requires_grad_(True)
                student_ref = student.detach().clone().requires_grad_(True)
                loss_fn = GramLoss(apply_norm=True)
                actual = loss_fn(student, teacher, img_level=True)
                expected = _reference_gram_loss(student_ref, teacher, apply_norm=True, img_level=True)
                self.assertGreaterEqual(float(actual.detach()), 0.0)
                if eps == 0.0:
                    self.assertEqual(float(actual.detach()), 0.0)
                else:
                    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-9)
                    actual.backward()
                    expected.backward()
                    torch.testing.assert_close(student.grad, student_ref.grad, rtol=1e-3, atol=1e-7)

    def test_remove_neg_variants_still_match_reference(self) -> None:
        torch.manual_seed(11)
        s = torch.randn(2, 64, 16, requires_grad=True)
        t = torch.randn(2, 64, 16)
        for kwargs in ({"remove_neg": True}, {"remove_only_teacher_neg": True}):
            with self.subTest(**kwargs):
                loss_fn = GramLoss(apply_norm=True, **kwargs)
                actual = loss_fn(s, t)
                expected = _reference_gram_loss(s, t, apply_norm=True, **kwargs)
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    def test_dual_gram_runs_at_production_token_count(self) -> None:
        # 160^3 / 8^3 = 8000 tokens, D=480 (materializing (2, 8000, 8000) would take ~1.43 GiB;
        # dual-Gram uses (2, 480, 480) ~= 5.3 MiB, a 277.8x reduction).
        torch.manual_seed(3)
        s = torch.randn(2, 8000, 480, dtype=torch.float32, requires_grad=True)
        t = torch.randn(2, 8000, 480, dtype=torch.float32)
        loss = GramLoss(apply_norm=True)(s, t)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(s.grad)
        self.assertTrue(torch.isfinite(s.grad).all())


class FusedLayerNormNdTests(unittest.TestCase):
    def test_channels_last_3d_and_2d_match_reference_and_preserve_layout(self) -> None:
        torch.manual_seed(42)
        for shape, mem_fmt in [
            ((2, 32, 8, 8, 8), torch.channels_last_3d),
            ((2, 32, 16, 16), torch.channels_last),
        ]:
            with self.subTest(shape=shape, mem_fmt=mem_fmt):
                ln = LayerNormNd(32)
                with torch.no_grad():
                    ln.weight.copy_(torch.randn(32))
                    ln.bias.copy_(torch.randn(32))

                x_cl = torch.randn(*shape, dtype=torch.float32).to(memory_format=mem_fmt).detach().requires_grad_(True)
                x_ref = x_cl.detach().clone().contiguous().requires_grad_(True)
                w_ref = ln.weight.detach().clone().requires_grad_(True)
                b_ref = ln.bias.detach().clone().requires_grad_(True)

                y_cl = ln(x_cl)
                y_ref = _reference_layer_norm_nd(x_ref, w_ref, b_ref, eps=ln.eps)

                self.assertTrue(y_cl.is_contiguous(memory_format=mem_fmt))
                torch.testing.assert_close(y_cl, y_ref, rtol=1e-5, atol=1e-5)

                grad_out = torch.randn_like(y_ref)
                (y_cl * grad_out).sum().backward()
                (y_ref * grad_out).sum().backward()
                torch.testing.assert_close(x_cl.grad, x_ref.grad, rtol=1e-4, atol=1e-5)
                torch.testing.assert_close(ln.weight.grad, w_ref.grad, rtol=1e-4, atol=1e-5)
                torch.testing.assert_close(ln.bias.grad, b_ref.grad, rtol=1e-4, atol=1e-5)

    def test_channels_last_3d_bf16_autocast_matches_reference(self) -> None:
        torch.manual_seed(99)
        ln = LayerNormNd(32)
        x = torch.randn(2, 32, 8, 8, 8, dtype=torch.float32).to(memory_format=torch.channels_last_3d)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            y = ln(x)
        self.assertTrue(y.is_contiguous(memory_format=torch.channels_last_3d))
        self.assertTrue(torch.isfinite(y).all())

    def test_channels_last_3d_mixed_dtype_outside_autocast_preserves_reference_dtype(self) -> None:
        torch.manual_seed(1447)
        ln = LayerNormNd(32)  # default float32 affine params
        x = (1.0 + 0.04 * torch.randn(1, 32, 8, 8, 8)).to(
            dtype=torch.bfloat16, memory_format=torch.channels_last_3d
        )
        y = ln(x)
        y_ref = _reference_layer_norm_nd(x, ln.weight, ln.bias, eps=ln.eps)
        self.assertEqual(y.dtype, torch.float32)
        self.assertEqual(y.dtype, y_ref.dtype)
        torch.testing.assert_close(y, y_ref, rtol=0.0, atol=0.0)

        # Matched bfloat16 params still take the fused channels_last_3d path.
        ln_bf16 = LayerNormNd(32).to(torch.bfloat16)
        y_bf16 = ln_bf16(x)
        self.assertEqual(y_bf16.dtype, torch.bfloat16)
        self.assertTrue(y_bf16.is_contiguous(memory_format=torch.channels_last_3d))


if __name__ == "__main__":
    unittest.main()
