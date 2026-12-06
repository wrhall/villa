import torch


def _concat_if_multi_task(output, is_multi_task: bool, concat_fn):
    if not is_multi_task:
        return output
    if concat_fn is None:
        raise ValueError("concat_fn must be provided for multi-task models")
    return concat_fn(output)


def infer_with_tta_batched_3d(model, inputs: torch.Tensor,
                               *, is_multi_task: bool = False,
                               concat_multi_task_outputs=None) -> torch.Tensor:
    """
    Batched TTA for 3D mirroring - processes all 8 flips in a single forward pass.

    This reduces kernel launch overhead from 8 separate model calls to 1.
    Requires 8x GPU memory compared to sequential, but provides ~40-60% speedup.

    Args:
        model: The neural network model
        inputs: Input tensor of shape (B, C, D, H, W)
        is_multi_task: If True, model returns a dict
        concat_multi_task_outputs: Function to concatenate multi-task outputs

    Returns:
        Averaged output tensor of shape (B, C_out, D, H, W)
    """
    B, C, D, H, W = inputs.shape

    # Create all 8 flip combinations efficiently
    # Stack along a new dimension: (8, B, C, D, H, W)
    augmented = torch.stack([
        inputs,                                      # m0: original
        torch.flip(inputs, dims=[-1]),               # m1: flip X
        torch.flip(inputs, dims=[-2]),               # m2: flip Y
        torch.flip(inputs, dims=[-3]),               # m3: flip Z
        torch.flip(inputs, dims=[-1, -2]),           # m4: flip XY
        torch.flip(inputs, dims=[-1, -3]),           # m5: flip XZ
        torch.flip(inputs, dims=[-2, -3]),           # m6: flip YZ
        torch.flip(inputs, dims=[-1, -2, -3]),       # m7: flip XYZ
    ], dim=0)

    # Reshape for batch processing: (8*B, C, D, H, W)
    augmented = augmented.view(8 * B, C, D, H, W)

    # Single forward pass for all augmentations
    outputs = model(augmented)

    # Handle multi-task outputs
    if is_multi_task and concat_multi_task_outputs:
        outputs = concat_multi_task_outputs(outputs)

    # Get output channel count and reshape: (8, B, C_out, D, H, W)
    C_out = outputs.shape[1]
    outputs = outputs.view(8, B, C_out, D, H, W)

    # Reverse the flips on outputs (in-place for memory efficiency)
    outputs[1] = torch.flip(outputs[1], dims=[-1])
    outputs[2] = torch.flip(outputs[2], dims=[-2])
    outputs[3] = torch.flip(outputs[3], dims=[-3])
    outputs[4] = torch.flip(outputs[4], dims=[-1, -2])
    outputs[5] = torch.flip(outputs[5], dims=[-1, -3])
    outputs[6] = torch.flip(outputs[6], dims=[-2, -3])
    outputs[7] = torch.flip(outputs[7], dims=[-1, -2, -3])

    # Average across augmentations
    return outputs.mean(dim=0)


def infer_with_tta_batched_2d(model, inputs: torch.Tensor,
                               *, is_multi_task: bool = False,
                               concat_multi_task_outputs=None) -> torch.Tensor:
    """
    Batched TTA for 2D mirroring - processes all 4 flips in a single forward pass.
    """
    B, C, H, W = inputs.shape

    # Create all 4 flip combinations: (4, B, C, H, W)
    augmented = torch.stack([
        inputs,                            # m0: original
        torch.flip(inputs, dims=[-1]),     # m1: flip W
        torch.flip(inputs, dims=[-2]),     # m2: flip H
        torch.flip(inputs, dims=[-2, -1]), # m3: flip HW
    ], dim=0)

    # Reshape: (4*B, C, H, W)
    augmented = augmented.view(4 * B, C, H, W)

    # Single forward pass
    outputs = model(augmented)

    if is_multi_task and concat_multi_task_outputs:
        outputs = concat_multi_task_outputs(outputs)

    C_out = outputs.shape[1]
    outputs = outputs.view(4, B, C_out, H, W)

    # Reverse flips
    outputs[1] = torch.flip(outputs[1], dims=[-1])
    outputs[2] = torch.flip(outputs[2], dims=[-2])
    outputs[3] = torch.flip(outputs[3], dims=[-2, -1])

    return outputs.mean(dim=0)


def _accumulate_tta_views(
    model,
    inputs: torch.Tensor,
    transforms,
    *,
    is_multi_task: bool = False,
    concat_multi_task_outputs=None,
) -> torch.Tensor:
    """Run TTA views sequentially and accumulate into a single running buffer.

    Keeping only the running accumulator and the active view output alive avoids
    holding all raw outputs, all un-transformed copies, and a stacked tensor
    simultaneously (cutting peak output-buffer memory by 12x for 3D mirroring).
    """
    n_views = len(transforms)
    acc = None
    out_dtype = None

    for fwd_fn, inv_fn in transforms:
        x = inputs if fwd_fn is None else fwd_fn(inputs)
        out = _concat_if_multi_task(model(x), is_multi_task, concat_multi_task_outputs)
        del x
        if inv_fn is not None:
            out = inv_fn(out)

        if acc is None:
            out_dtype = out.dtype
            # Accumulate half/bfloat16 views in float32 (matching torch.mean's internal
            # reduction precision and avoiding fp16 sum overflow), then cast back once.
            if out_dtype in (torch.float16, torch.bfloat16):
                acc = out.to(dtype=torch.float32)
            else:
                acc = out.clone()
        elif torch.is_grad_enabled() and (acc.requires_grad or out.requires_grad):
            acc = acc + (out.to(dtype=torch.float32) if acc.dtype != out.dtype else out)
        else:
            acc.add_(out)
        del out

    if torch.is_grad_enabled() and acc.requires_grad:
        acc = acc / n_views
    else:
        acc.div_(n_views)
    return acc.to(dtype=out_dtype) if acc.dtype != out_dtype else acc


def infer_with_tta_sequential(model,
                               inputs: torch.Tensor,
                               tta_type: str = 'mirroring',
                               *,
                               is_multi_task: bool = False,
                               concat_multi_task_outputs=None) -> torch.Tensor:
    """
    Sequential TTA with streaming in-place accumulation across augmentations.
    Used as fallback when batched TTA runs out of memory (and for non-CUDA / rotation TTA).
    """
    spatial_dims = inputs.ndim - 2

    if tta_type == 'mirroring':
        flip_axes = (
            (None, (-1,), (-2,), (-3,), (-1, -2), (-1, -3), (-2, -3), (-1, -2, -3))
            if spatial_dims == 3
            else (None, (-1,), (-2,), (-2, -1))
        )
        transforms = [
            (None, None) if dims is None else (
                (lambda t, d=dims: torch.flip(t, dims=d)),
                (lambda t, d=dims: torch.flip(t, dims=d)),
            )
            for dims in flip_axes
        ]
    else:  # rotation
        swap_axes = (
            (None, (-3, -1), (-3, -2))
            if spatial_dims == 3
            else (None, (-2, -1))
        )
        transforms = [
            (None, None) if axes is None else (
                (lambda t, a=axes: torch.transpose(t, a[0], a[1])),
                (lambda t, a=axes: torch.transpose(t, a[0], a[1])),
            )
            for axes in swap_axes
        ]

    return _accumulate_tta_views(
        model,
        inputs,
        transforms,
        is_multi_task=is_multi_task,
        concat_multi_task_outputs=concat_multi_task_outputs,
    )


# Global flag to track if batched TTA has failed (to avoid repeated OOM errors)
_batched_tta_disabled = False


def infer_with_tta(model,
                   inputs: torch.Tensor,
                   tta_type: str = 'mirroring',
                   *,
                   is_multi_task: bool = False,
                   concat_multi_task_outputs=None,
                   use_batched: bool = True) -> torch.Tensor:
    """
    Apply TTA for 3D or 2D models with automatic batched/sequential selection.

    - For 3D, inputs: (B, C, D, H, W) → returns (B, C, D, H, W)
    - For 2D, inputs: (B, C, H, W) → returns (B, C, H, W)

    - tta_type: 'mirroring' uses 8 flip combinations (batched by default)
                'rotation' uses axis transpositions (sequential only)
    - use_batched: If True, try batched TTA first for mirroring (40-60% faster).
                   Falls back to sequential on OOM.
    """
    global _batched_tta_disabled

    if tta_type not in ('mirroring', 'rotation'):
        raise ValueError(f"Unsupported tta_type: {tta_type}")

    ndim = inputs.ndim
    if ndim < 4:
        raise ValueError(f"infer_with_tta expects at least 4D input (B,C,...) got {ndim}D")
    spatial_dims = ndim - 2
    if spatial_dims not in (2, 3):
        raise ValueError(f"infer_with_tta expects 2D or 3D spatial dims, got {spatial_dims}")

    # Use batched TTA for mirroring if enabled and not previously failed.
    # It needs ~8x the activation memory and its out-of-memory fallback only
    # exists on CUDA, so other devices (CPU, MPS) run the flips one at a time.
    if (tta_type == 'mirroring' and use_batched and not _batched_tta_disabled
            and inputs.device.type == 'cuda'):
        try:
            if spatial_dims == 3:
                return infer_with_tta_batched_3d(
                    model, inputs,
                    is_multi_task=is_multi_task,
                    concat_multi_task_outputs=concat_multi_task_outputs
                )
            else:
                return infer_with_tta_batched_2d(
                    model, inputs,
                    is_multi_task=is_multi_task,
                    concat_multi_task_outputs=concat_multi_task_outputs
                )
        except torch.cuda.OutOfMemoryError:
            # Batched TTA failed due to OOM, disable for rest of session
            _batched_tta_disabled = True
            torch.cuda.empty_cache()
            # Fall through to sequential

    # Sequential TTA (fallback or for rotation)
    return infer_with_tta_sequential(
        model, inputs, tta_type,
        is_multi_task=is_multi_task,
        concat_multi_task_outputs=concat_multi_task_outputs
    )
