# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.
#
# Modified for Dinovol's training pipeline.

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GramLoss(nn.Module):
    """Mean-squared error between student and teacher Gram matrices."""

    def __init__(
        self,
        *,
        apply_norm: bool = True,
        remove_neg: bool = False,
        remove_only_teacher_neg: bool = False,
    ) -> None:
        super().__init__()
        if remove_neg and remove_only_teacher_neg:
            raise ValueError("remove_neg and remove_only_teacher_neg are mutually exclusive.")
        self.apply_norm = bool(apply_norm)
        self.remove_neg = bool(remove_neg)
        self.remove_only_teacher_neg = bool(remove_only_teacher_neg)
        self.mse_loss = nn.MSELoss()

    def forward(
        self,
        student_features: torch.Tensor,
        teacher_features: torch.Tensor,
        *,
        img_level: bool = True,
    ) -> torch.Tensor:
        if img_level and (student_features.ndim != 3 or teacher_features.ndim != 3):
            raise ValueError("img_level Gram loss expects (B, N, D) student and teacher features.")
        if student_features.ndim != teacher_features.ndim:
            raise ValueError(
                f"student and teacher features must have the same rank, got {student_features.ndim} and {teacher_features.ndim}."
            )

        student = student_features.float()
        teacher = teacher_features.float()

        if self.apply_norm:
            student = F.normalize(student, dim=-1)
            teacher = F.normalize(teacher, dim=-1)

        if not img_level:
            if student.ndim == 3:
                # Preserve per-sample independence by forming feature-feature
                # Gram matrices for each sample instead of mixing tokens across
                # the whole batch.
                student = student.transpose(-1, -2)
                teacher = teacher.transpose(-1, -2)
            elif student.ndim != 2:
                raise ValueError("non-img-level Gram loss expects (N, D) or (B, N, D) features.")

        if not self.remove_neg and not self.remove_only_teacher_neg and student.shape[-2] > student.shape[-1]:
            # Exact dual-Gram trace identity in terms of delta = student - teacher:
            #   S S^T - T T^T = T delta^T + delta T^T + delta delta^T
            #   ||S S^T - T T^T||_F^2 = 2 tr(A_td^2) + 2 tr(A_tt A_dd) + 4 tr(A_td A_dd) + tr(A_dd^2)
            # where A_tt = T^T T, A_td = T^T delta, A_dd = delta^T delta are (*, K, K) instead of (*, M, M).
            # Expanding around delta avoids O(1) - O(1) catastrophic cancellation when S ~= T (even under TF32)
            # while cutting VRAM by (M / K)^2 (e.g. 72.8x at 4096/480, 277.8x at 8000/480) and FLOPs by ~M / K.
            delta = student - teacher
            teacher_t = teacher.transpose(-1, -2)
            delta_t = delta.transpose(-1, -2)
            att = torch.matmul(teacher_t, teacher)
            atd = torch.matmul(teacher_t, delta)
            add = torch.matmul(delta_t, delta)
            accum_dtype = torch.float32 if student.device.type == "mps" else torch.float64
            sq_err = (
                2.0 * (atd * atd.transpose(-1, -2)).sum(dtype=accum_dtype)
                + 2.0 * (att * add).sum(dtype=accum_dtype)
                + 4.0 * (atd * add).sum(dtype=accum_dtype)
                + (add * add).sum(dtype=accum_dtype)
            )
            num_entries = int(student[..., 0, 0].numel()) * int(student.shape[-2]) * int(student.shape[-2])
            return (sq_err / float(num_entries)).clamp_min(0.0).to(student.dtype)

        teacher_sim = torch.matmul(teacher, teacher.transpose(-1, -2))
        student_sim = torch.matmul(student, student.transpose(-1, -2))

        if self.remove_neg:
            teacher_sim = teacher_sim.clamp_min_(0.0)
            student_sim = student_sim.clamp_min_(0.0)
        elif self.remove_only_teacher_neg:
            teacher_neg = teacher_sim < 0
            teacher_sim = teacher_sim.masked_fill(teacher_neg, 0.0)
            student_sim = student_sim.masked_fill(teacher_neg & (student_sim < 0), 0.0)

        return self.mse_loss(student_sim, teacher_sim)
