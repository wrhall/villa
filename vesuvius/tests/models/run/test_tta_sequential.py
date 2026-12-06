from __future__ import annotations

import gc
import unittest
import weakref

import torch

from vesuvius.models.run import tta


def _reference_sequential(model, inputs: torch.Tensor, tta_type: str, is_multi_task: bool = False, concat_fn=None):
    spatial_dims = inputs.ndim - 2
    if tta_type == "mirroring":
        axes_list = (
            [None, [-1], [-2], [-3], [-1, -2], [-1, -3], [-2, -3], [-1, -2, -3]]
            if spatial_dims == 3
            else [None, [-1], [-2], [-2, -1]]
        )
        outs = []
        for dims in axes_list:
            y = model(inputs if dims is None else torch.flip(inputs, dims=dims))
            if is_multi_task:
                y = concat_fn(y)
            outs.append(y if dims is None else torch.flip(y, dims=dims))
        return torch.mean(torch.stack(outs, dim=0), dim=0)
    axes_list = [None, (-3, -1), (-3, -2)] if spatial_dims == 3 else [None, (-2, -1)]
    outs = []
    for axes in axes_list:
        y = model(inputs if axes is None else torch.transpose(inputs, axes[0], axes[1]))
        if is_multi_task:
            y = concat_fn(y)
        outs.append(y if axes is None else torch.transpose(y, axes[0], axes[1]))
    return torch.mean(torch.stack(outs, dim=0), dim=0)


class SequentialTTATests(unittest.TestCase):
    def test_sequential_tta_matches_stacked_reference(self) -> None:
        torch.manual_seed(1447)
        for tta_type in ("mirroring", "rotation"):
            for spatial_dims in (2, 3):
                for dtype in (torch.float32, torch.bfloat16, torch.float16):
                    with self.subTest(tta_type=tta_type, spatial_dims=spatial_dims, dtype=dtype):
                        if spatial_dims == 3:
                            model = torch.nn.Conv3d(1, 3, kernel_size=3, padding=1).to(dtype).eval()
                            inputs = torch.randn(2, 1, 8, 8, 8, dtype=dtype)
                        else:
                            model = torch.nn.Conv2d(1, 3, kernel_size=3, padding=1).to(dtype).eval()
                            inputs = torch.randn(2, 1, 16, 16, dtype=dtype)
                        with torch.inference_mode():
                            actual = tta.infer_with_tta_sequential(model, inputs, tta_type)
                            expected = _reference_sequential(model, inputs, tta_type)
                        atol = 1e-6 if dtype == torch.float32 else 0.0
                        rtol = 1e-5 if dtype == torch.float32 else 0.0
                        self.assertEqual(actual.dtype, expected.dtype)
                        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)

    def test_sequential_tta_matches_batched_mirroring_3d_and_2d(self) -> None:
        torch.manual_seed(7)
        for conv_cls, shape, batched_fn in [
            (torch.nn.Conv3d, (2, 1, 8, 8, 8), tta.infer_with_tta_batched_3d),
            (torch.nn.Conv2d, (2, 1, 16, 16), tta.infer_with_tta_batched_2d),
        ]:
            model = conv_cls(1, 2, kernel_size=3, padding=1).eval()
            inputs = torch.randn(*shape)
            with torch.inference_mode():
                seq = tta.infer_with_tta_sequential(model, inputs, "mirroring")
                bat = batched_fn(model, inputs)
            torch.testing.assert_close(seq, bat, rtol=1e-5, atol=1e-6)

    def test_sequential_tta_multi_task_and_no_input_aliasing(self) -> None:
        torch.manual_seed(19)
        inputs = torch.randn(1, 2, 6, 6, 6)
        inputs_snapshot = inputs.clone()

        def multi_task_identity(x: torch.Tensor):
            return {"a": x, "b": x * 2.0}

        concat_fn = lambda d: torch.cat([d["a"], d["b"]], dim=1)
        with torch.inference_mode():
            actual = tta.infer_with_tta_sequential(
                multi_task_identity, inputs, "mirroring", is_multi_task=True, concat_multi_task_outputs=concat_fn
            )
            expected = _reference_sequential(
                multi_task_identity, inputs, "mirroring", is_multi_task=True, concat_fn=concat_fn
            )
            # Direct identity model with float16 + rotation (transpose returns a view!)
            id_out = tta.infer_with_tta_sequential(torch.nn.Identity(), inputs.half(), "rotation")

        torch.testing.assert_close(inputs, inputs_snapshot, rtol=0, atol=0)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(id_out, inputs.half(), rtol=1e-3, atol=1e-3)

    def test_sequential_tta_releases_prior_view_outputs_immediately(self) -> None:
        """Verify 0 prior view output tensors remain alive while computing subsequent views."""
        live_refs: list[weakref.ref] = []
        max_live_during_call = 0

        class TrackingModel(torch.nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                nonlocal max_live_during_call
                gc.collect()
                alive = sum(1 for r in live_refs if r() is not None)
                max_live_during_call = max(max_live_during_call, alive)
                out = x + 1.0
                live_refs.append(weakref.ref(out))
                return out

        inputs = torch.randn(1, 2, 8, 8, 8)
        with torch.inference_mode():
            out = tta.infer_with_tta_sequential(TrackingModel(), inputs, "mirroring")

        self.assertEqual(out.shape, inputs.shape)
        self.assertEqual(max_live_during_call, 0)


if __name__ == "__main__":
    unittest.main()
