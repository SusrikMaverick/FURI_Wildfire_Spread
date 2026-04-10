#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stronger paper-grade training script for the wildfire next-day active-fire
forecasting dataset.

What is intentionally preserved from the original script:
- dataset-root / experiment-root CLI workflow
- manifest/config loading
- fire-level split creation and leakage prevention
- train-only normalization and class-stat computation
- masked targets and masked metrics
- same dataset assumptions and same experiment output structure

What is upgraded on the ML side:
- temporal-fusion residual U-Net instead of plain channel-stacked U-Net
- squeeze-excitation residual blocks and multi-scale bottleneck context
- EMA model averaging
- stronger loss for extreme imbalance: BCE + soft Dice + focal Tversky
- deep supervision on the primary y_active head
- warmup + cosine LR schedule
- gradient clipping
- validation threshold sweep and approximate PR-AUC
- model selection on tuned validation Dice rather than fixed threshold 0.5
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import DefaultDict, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torch.utils.data.distributed import DistributedSampler


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------

def log(msg: str) -> None:
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    rank = int(os.environ.get("RANK", "0"))
    if rank == 0:
        print(f"[{stamp}] {msg}", flush=True)


def seed_everything(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
    if hasattr(torch, "set_float32_matmul_precision"):
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass


def is_distributed() -> bool:
    return int(os.environ.get("WORLD_SIZE", "1")) > 1


def get_rank() -> int:
    return int(os.environ.get("RANK", "0"))


def get_world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def setup_distributed() -> None:
    if is_distributed() and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend, init_method="env://")


def cleanup_distributed() -> None:
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def barrier() -> None:
    if dist.is_initialized():
        dist.barrier()


def all_reduce_tensor(t: torch.Tensor, op=dist.ReduceOp.SUM) -> torch.Tensor:
    if dist.is_initialized():
        dist.all_reduce(t, op=op)
    return t


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, DDP) else model


# -----------------------------------------------------------------------------
# Dataset feature specification
# -----------------------------------------------------------------------------

NLCD_CLASSES = [0, 11, 12, 21, 22, 23, 24, 31, 41, 42, 43, 51, 52, 71, 72, 73, 74, 81, 82, 90, 95]
NLCD_TO_INDEX = {code: idx for idx, code in enumerate(NLCD_CLASSES)}
NLCD_UNKNOWN_NAME = "nlcd_is_unknown"


@dataclass
class FeatureSpec:
    static_bands: List[str]
    per_lag_bands: List[str]
    time_bands: List[str]
    label_bands: List[str]
    history_days: int
    patch_px: int

    @property
    def landcover_static_index(self) -> int:
        return self.static_bands.index("nlcd_landcover")

    @property
    def static_continuous_indices(self) -> List[int]:
        return [i for i, b in enumerate(self.static_bands) if b != "nlcd_landcover"]

    @property
    def per_lag_continuous_indices(self) -> List[int]:
        exclude = {"gm_valid", "fire_bin", "fire_valid"}
        return [i for i, b in enumerate(self.per_lag_bands) if b not in exclude]

    @property
    def per_lag_fire_bin_index(self) -> int:
        return self.per_lag_bands.index("fire_bin")

    @property
    def per_lag_fire_valid_index(self) -> int:
        return self.per_lag_bands.index("fire_valid")

    @property
    def per_lag_gm_valid_index(self) -> int:
        return self.per_lag_bands.index("gm_valid")

    @property
    def nlcd_count(self) -> int:
        return len(NLCD_CLASSES) + 1

    @property
    def n_static_context_channels(self) -> int:
        return len(self.static_continuous_indices) + self.nlcd_count + len(self.time_bands)

    @property
    def n_dynamic_channels_total(self) -> int:
        return self.history_days * len(self.per_lag_bands)

    @property
    def n_input_channels(self) -> int:
        return self.n_static_context_channels + self.n_dynamic_channels_total

    @property
    def static_cont_count(self) -> int:
        return len(self.static_continuous_indices)

    @property
    def per_lag_count(self) -> int:
        return len(self.per_lag_bands)

    def input_channel_names(self) -> List[str]:
        names: List[str] = []
        for idx in self.static_continuous_indices:
            names.append(self.static_bands[idx])
        names.extend([f"nlcd_is_{c}" for c in NLCD_CLASSES])
        names.append(NLCD_UNKNOWN_NAME)
        for lag in range(self.history_days):
            for band in self.per_lag_bands:
                names.append(f"{band}_lag{lag}")
        names.extend(self.time_bands)
        return names

    def continuous_input_channel_indices(self) -> List[int]:
        indices: List[int] = []
        cursor = 0
        for _ in self.static_continuous_indices:
            indices.append(cursor)
            cursor += 1
        cursor += self.nlcd_count
        for _lag in range(self.history_days):
            for j, _band in enumerate(self.per_lag_bands):
                if j in self.per_lag_continuous_indices:
                    indices.append(cursor + j)
            cursor += len(self.per_lag_bands)
        return indices

    def current_fire_input_channel_index(self) -> int:
        offset = self.static_cont_count + self.nlcd_count
        return offset + self.per_lag_fire_bin_index

    def split_input_tensor(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: B C H W
        static_cont_end = self.static_cont_count
        nlcd_end = static_cont_end + self.nlcd_count
        dynamic_end = nlcd_end + self.n_dynamic_channels_total
        static_cont = x[:, :static_cont_end]
        nlcd = x[:, static_cont_end:nlcd_end]
        dynamic_flat = x[:, nlcd_end:dynamic_end]
        time = x[:, dynamic_end:]
        static_context = torch.cat([static_cont, nlcd, time], dim=1)
        b, _, h, w = dynamic_flat.shape
        dynamic = dynamic_flat.reshape(b, self.history_days, self.per_lag_count, h, w)
        return static_context, dynamic


class InputAssembler:
    def __init__(self, feature_spec: FeatureSpec):
        self.fs = feature_spec
        self.input_names = self.fs.input_channel_names()
        self.continuous_indices = self.fs.continuous_input_channel_indices()
        self.current_fire_idx = self.fs.current_fire_input_channel_index()

    def expected_continuous_channel_names(self) -> List[str]:
        return [self.input_names[i] for i in self.continuous_indices]

    def build_input(self, npz_obj: Dict[str, np.ndarray]) -> np.ndarray:
        x_static = np.asarray(npz_obj["x_static"], dtype=np.float32)
        x_dynamic = np.asarray(npz_obj["x_dynamic"], dtype=np.float32)
        x_time = np.asarray(npz_obj["x_time"], dtype=np.float32)

        static_cont = x_static[:, :, self.fs.static_continuous_indices]

        landcover = np.rint(x_static[:, :, self.fs.landcover_static_index]).astype(np.int32)
        nlcd_onehot = np.zeros((landcover.shape[0], landcover.shape[1], self.fs.nlcd_count), dtype=np.float32)
        known_mask = np.zeros_like(landcover, dtype=bool)
        for raw_code, idx in NLCD_TO_INDEX.items():
            mask = landcover == raw_code
            if np.any(mask):
                nlcd_onehot[:, :, idx][mask] = 1.0
                known_mask |= mask
        nlcd_onehot[:, :, -1][~known_mask] = 1.0

        dyn = np.transpose(x_dynamic, (2, 3, 0, 1))
        dyn = dyn.reshape(self.fs.history_days * len(self.fs.per_lag_bands), self.fs.patch_px, self.fs.patch_px)
        dyn = np.transpose(dyn, (1, 2, 0))

        x = np.concatenate([static_cont, nlcd_onehot, dyn, x_time], axis=2)
        x = np.transpose(x, (2, 0, 1))
        return x.astype(np.float32, copy=False)


# -----------------------------------------------------------------------------
# Split creation with fire-level leakage prevention
# -----------------------------------------------------------------------------

def allocate_counts(n: int, train_ratio: float, val_ratio: float, test_ratio: float) -> Tuple[int, int, int]:
    if n <= 0:
        return 0, 0, 0
    n_train = int(math.floor(n * train_ratio))
    n_val = int(math.floor(n * val_ratio))
    n_test = n - n_train - n_val
    if n >= 3:
        if n_train == 0:
            n_train = 1
        if n_val == 0:
            n_val = 1
        n_test = n - n_train - n_val
        if n_test == 0:
            if n_train >= n_val and n_train > 1:
                n_train -= 1
            elif n_val > 1:
                n_val -= 1
            n_test = 1
    return n_train, n_val, n_test


def build_or_load_event_splits(
    manifest_df: pd.DataFrame,
    dataset_root: Path,
    seed: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    overwrite: bool = False,
) -> pd.DataFrame:
    split_path = dataset_root / f"event_splits_seed{seed}_train{train_ratio:.2f}_val{val_ratio:.2f}_test{test_ratio:.2f}.csv"
    if split_path.exists() and not overwrite:
        split_df = pd.read_csv(split_path)
        required = {"event_id", "split", "ignition_year", "ignition_date", "n_samples"}
        missing = required - set(split_df.columns)
        if missing:
            raise ValueError(f"Existing split file is missing columns: {sorted(missing)}")
        return split_df

    events = (
        manifest_df[["event_id", "fire_group_id", "ignition_date", "year", "burn_acres"]]
        .drop_duplicates(subset=["event_id"])
        .rename(columns={"year": "ignition_year"})
        .copy()
    )
    counts = manifest_df.groupby("event_id").size().rename("n_samples").reset_index()
    events = events.merge(counts, on="event_id", how="left")

    split_records = []
    rng_global = np.random.RandomState(seed)
    for year, g in events.groupby("ignition_year", sort=True):
        g = g.copy().reset_index(drop=True)
        perm = rng_global.permutation(len(g))
        g = g.iloc[perm].reset_index(drop=True)
        n_train, n_val, n_test = allocate_counts(len(g), train_ratio, val_ratio, test_ratio)
        split_labels = (["train"] * n_train) + (["val"] * n_val) + (["test"] * n_test)
        if len(split_labels) != len(g):
            raise RuntimeError("Split allocation length mismatch.")
        g["split"] = split_labels
        split_records.append(g)

    split_df = pd.concat(split_records, ignore_index=True)
    split_df = split_df[["event_id", "fire_group_id", "split", "ignition_year", "ignition_date", "burn_acres", "n_samples"]]
    split_df.to_csv(split_path, index=False)
    log(f"Wrote fire-level split file: {split_path}")
    return split_df


def load_external_event_splits(split_csv: Path) -> pd.DataFrame:
    split_df = pd.read_csv(split_csv)
    required = {"event_id", "split"}
    missing = required - set(split_df.columns)
    if missing:
        raise ValueError(f"External split file is missing columns: {sorted(missing)}")
    allowed = {"train", "val", "test"}
    bad = set(split_df["split"].unique()) - allowed
    if bad:
        raise ValueError(f"External split file has unsupported split names: {sorted(bad)}")
    split_df = split_df.drop_duplicates(subset=["event_id"], keep="last").copy()
    return split_df


# -----------------------------------------------------------------------------
# Stats / normalization
# -----------------------------------------------------------------------------

def safe_std_from_sums(sum_x: np.ndarray, sum_x2: np.ndarray, count: int) -> np.ndarray:
    mean = sum_x / max(count, 1)
    var = (sum_x2 / max(count, 1)) - np.square(mean)
    var = np.maximum(var, 1e-12)
    std = np.sqrt(var)
    std[std < 1e-6] = 1.0
    return std


def compute_train_statistics(
    train_df: pd.DataFrame,
    assembler: InputAssembler,
    stats_path: Path,
    overwrite: bool = False,
) -> Dict[str, object]:
    expected_cont_names = assembler.expected_continuous_channel_names()
    if stats_path.exists() and not overwrite:
        with open(stats_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if (
            cached.get("continuous_channel_names") == expected_cont_names
            and len(cached.get("mean", [])) == len(expected_cont_names)
            and len(cached.get("std", [])) == len(expected_cont_names)
        ):
            return cached
        log("Existing train_stats.json is incompatible with the current input specification; recomputing.")

    cont_idx = assembler.continuous_indices
    n_cont = len(cont_idx)
    sum_x = np.zeros(n_cont, dtype=np.float64)
    sum_x2 = np.zeros(n_cont, dtype=np.float64)
    pixel_count = 0

    active_pos = 0.0
    active_valid = 0.0
    new_pos = 0.0
    new_valid = 0.0

    for row in train_df.itertuples(index=False):
        with np.load(row.file_path, allow_pickle=True) as npz_obj:
            x = assembler.build_input(npz_obj)
            y_active = np.asarray(npz_obj["y_active"], dtype=np.float32)
            y_valid = np.asarray(npz_obj["y_valid"], dtype=np.float32)
            y_new = np.asarray(npz_obj["y_new"], dtype=np.float32)
            y_new_valid = np.asarray(npz_obj["y_new_valid"], dtype=np.float32)

        xc = x[cont_idx, :, :].reshape(n_cont, -1)
        sum_x += xc.sum(axis=1)
        sum_x2 += np.square(xc).sum(axis=1)
        pixel_count += xc.shape[1]

        active_pos += float((y_active * y_valid).sum())
        active_valid += float(y_valid.sum())
        new_pos += float((y_new * y_new_valid).sum())
        new_valid += float(y_new_valid.sum())

    mean = (sum_x / max(pixel_count, 1)).tolist()
    std = safe_std_from_sums(sum_x, sum_x2, pixel_count).tolist()

    def prevalence_to_pos_weight(pos: float, valid: float, max_clip: float = 100.0) -> float:
        pos = max(pos, 1.0)
        neg = max(valid - pos, 1.0)
        return float(min(max_clip, max(1.0, neg / pos)))

    stats = {
        "continuous_channel_indices": cont_idx,
        "continuous_channel_names": expected_cont_names,
        "mean": mean,
        "std": std,
        "n_train_samples": int(len(train_df)),
        "pixel_count_per_channel": int(pixel_count),
        "active_positive_pixels_masked": float(active_pos),
        "active_valid_pixels": float(active_valid),
        "new_positive_pixels_masked": float(new_pos),
        "new_valid_pixels": float(new_valid),
        "active_pos_weight": prevalence_to_pos_weight(active_pos, active_valid),
        "new_pos_weight": prevalence_to_pos_weight(new_pos, new_valid),
    }
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    log(f"Wrote train-only normalization/class stats: {stats_path}")
    return stats


# -----------------------------------------------------------------------------
# Dataset
# -----------------------------------------------------------------------------

class WildfireNPZDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        assembler: InputAssembler,
        norm_stats: Dict[str, object],
        target: str = "y_active",
        use_aux_y_new: bool = True,
    ) -> None:
        self.df = df.reset_index(drop=True).copy()
        self.assembler = assembler
        self.target = target
        self.use_aux_y_new = use_aux_y_new
        self.cont_idx = np.asarray(norm_stats["continuous_channel_indices"], dtype=np.int64)
        self.mean = np.asarray(norm_stats["mean"], dtype=np.float32)
        self.std = np.asarray(norm_stats["std"], dtype=np.float32)

    def __len__(self) -> int:
        return len(self.df)

    def _normalize(self, x: np.ndarray) -> np.ndarray:
        x = x.copy()
        x[self.cont_idx, :, :] = (x[self.cont_idx, :, :] - self.mean[:, None, None]) / self.std[:, None, None]
        return x

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        with np.load(row.file_path, allow_pickle=True) as npz_obj:
            x = self.assembler.build_input(npz_obj)
            x = self._normalize(x)
            y_active = np.asarray(npz_obj["y_active"], dtype=np.float32)
            y_new = np.asarray(npz_obj["y_new"], dtype=np.float32)
            y_valid = np.asarray(npz_obj["y_valid"], dtype=np.float32)
            y_new_valid = np.asarray(npz_obj["y_new_valid"], dtype=np.float32)

        sample_id = row.sample_id if "sample_id" in self.df.columns else Path(row.file_path).stem
        t_date = row.t_date if "t_date" in self.df.columns else ""
        return {
            "x": torch.from_numpy(x),
            "y_active": torch.from_numpy(y_active[None, :, :]),
            "y_new": torch.from_numpy(y_new[None, :, :]),
            "y_valid": torch.from_numpy(y_valid[None, :, :]),
            "y_new_valid": torch.from_numpy(y_new_valid[None, :, :]),
            "current_fire": torch.from_numpy(x[self.assembler.current_fire_idx:self.assembler.current_fire_idx + 1].copy()),
            "event_id": str(row.event_id),
            "sample_id": str(sample_id),
            "t_date": str(t_date),
        }


# -----------------------------------------------------------------------------
# Model
# -----------------------------------------------------------------------------

def _gn_groups(num_channels: int) -> int:
    for g in [16, 8, 4, 2, 1]:
        if num_channels % g == 0:
            return g
    return 1


class ConvGNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1, dilation: int = 1):
        super().__init__()
        padding = ((kernel_size - 1) // 2) * dilation
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=False)
        self.norm = nn.GroupNorm(_gn_groups(out_ch), out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class SqueezeExcite(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = F.adaptive_avg_pool2d(x, output_size=1)
        s = F.silu(self.fc1(s), inplace=True)
        s = torch.sigmoid(self.fc2(s))
        return x * s


class ResidualSEBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, dropout: float = 0.0):
        super().__init__()
        self.conv1 = ConvGNAct(in_ch, out_ch, kernel_size=3, stride=stride)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(_gn_groups(out_ch), out_ch)
        self.se = SqueezeExcite(out_ch)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.act = nn.SiLU(inplace=True)
        self.skip = None
        if in_ch != out_ch or stride != 1:
            self.skip = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(_gn_groups(out_ch), out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x if self.skip is None else self.skip(x)
        out = self.conv1(x)
        out = self.norm2(self.conv2(out))
        out = self.se(out)
        out = self.drop(out)
        out = out + identity
        return self.act(out)


class MultiScaleContextBlock(nn.Module):
    def __init__(self, channels: int, dropout: float = 0.0):
        super().__init__()
        hidden = max(channels // 2, 32)
        self.branch1 = ConvGNAct(channels, hidden, kernel_size=3, dilation=1)
        self.branch2 = ConvGNAct(channels, hidden, kernel_size=3, dilation=2)
        self.branch3 = ConvGNAct(channels, hidden, kernel_size=3, dilation=4)
        self.branch4 = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            ConvGNAct(channels, hidden, kernel_size=1),
        )
        self.fuse = ResidualSEBlock(hidden * 4, channels, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        b4 = self.branch4(x)
        b4 = F.interpolate(b4, size=(h, w), mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([b1, b2, b3, b4], dim=1))


class AttentionGate(nn.Module):
    def __init__(self, gate_ch: int, skip_ch: int, inter_ch: int):
        super().__init__()
        self.gate_proj = nn.Conv2d(gate_ch, inter_ch, kernel_size=1, bias=False)
        self.skip_proj = nn.Conv2d(skip_ch, inter_ch, kernel_size=1, bias=False)
        self.norm = nn.GroupNorm(_gn_groups(inter_ch), inter_ch)
        self.psi = nn.Conv2d(inter_ch, 1, kernel_size=1)

    def forward(self, gate: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        attn = self.gate_proj(gate) + self.skip_proj(skip)
        attn = F.silu(self.norm(attn), inplace=True)
        attn = torch.sigmoid(self.psi(attn))
        return skip * attn


class UpBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.attn = AttentionGate(out_ch, skip_ch, inter_ch=max(out_ch // 2, 16))
        self.block = ResidualSEBlock(out_ch + skip_ch, out_ch, dropout=dropout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        skip = self.attn(x, skip)
        x = torch.cat([x, skip], dim=1)
        return self.block(x)


class SpatialTemporalAttentionEncoder(nn.Module):
    """
    Spatially aware temporal encoder.

    Differences from the earlier encoder:
    - attention weights are learned per pixel instead of once per patch,
    - a lightweight temporal mixing layer shares information across adjacent lags,
    - the returned temporal weights are global summaries for logging only.
    """

    def __init__(self, in_ch: int, embed_ch: int, history_days: int, dropout: float = 0.0):
        super().__init__()
        self.history_days = history_days
        self.embed = nn.Sequential(
            ConvGNAct(in_ch, embed_ch, kernel_size=3),
            ResidualSEBlock(embed_ch, embed_ch, dropout=dropout),
        )
        self.temporal_conv = nn.Conv3d(
            embed_ch,
            embed_ch,
            kernel_size=(3, 1, 1),
            padding=(1, 0, 0),
            bias=False,
        )
        self.temporal_norm = nn.GroupNorm(_gn_groups(embed_ch), embed_ch)
        self.temporal_act = nn.SiLU(inplace=True)
        self.score_head = nn.Conv3d(embed_ch, 1, kernel_size=1, bias=True)
        self.time_bias = nn.Parameter(torch.linspace(0.20, -0.20, steps=history_days, dtype=torch.float32))
        self.lag_embed = nn.Parameter(torch.zeros(history_days, embed_ch))
        nn.init.normal_(self.lag_embed, mean=0.0, std=0.02)

    def forward(self, dynamic: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # dynamic: B T C H W
        b, t, c, h, w = dynamic.shape
        x = dynamic.reshape(b * t, c, h, w)
        emb = self.embed(x).view(b, t, -1, h, w)
        emb = emb + self.lag_embed[:t].view(1, t, -1, 1, 1)

        emb_3d = emb.permute(0, 2, 1, 3, 4)  # B E T H W
        mixed_3d = self.temporal_act(self.temporal_norm(self.temporal_conv(emb_3d))) + emb_3d
        mixed = mixed_3d.permute(0, 2, 1, 3, 4)  # B T E H W

        scores = self.score_head(mixed_3d).squeeze(1) + self.time_bias[:t].view(1, t, 1, 1)
        weights = torch.softmax(scores, dim=1).unsqueeze(2)  # B T 1 H W

        weighted_mean = (weights * mixed).sum(dim=1)
        temporal_max = mixed.max(dim=1).values
        most_recent = mixed[:, 0]
        diff_01 = mixed[:, 0] - mixed[:, 1] if t > 1 else torch.zeros_like(most_recent)
        diff_0last = mixed[:, 0] - mixed[:, -1] if t > 1 else torch.zeros_like(most_recent)
        fused = torch.cat([weighted_mean, temporal_max, most_recent, diff_01, diff_0last], dim=1)

        # Global summary only for logging / debugging.
        temporal_weights = weights.squeeze(2).mean(dim=(2, 3))
        return fused, temporal_weights


class TemporalFusionUNet(nn.Module):
    def __init__(
        self,
        feature_spec: FeatureSpec,
        base_channels: int = 32,
        temporal_embed_channels: Optional[int] = None,
        aux_y_new: bool = True,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.fs = feature_spec
        temporal_embed_channels = temporal_embed_channels or max(base_channels // 2, 16)
        chs = [base_channels, base_channels * 2, base_channels * 4, base_channels * 8]

        self.temporal_encoder = SpatialTemporalAttentionEncoder(
            in_ch=self.fs.per_lag_count,
            embed_ch=temporal_embed_channels,
            history_days=self.fs.history_days,
            dropout=dropout,
        )

        fused_in = self.fs.n_static_context_channels + 5 * temporal_embed_channels
        self.fusion = nn.Sequential(
            ConvGNAct(fused_in, chs[0], kernel_size=3),
            ResidualSEBlock(chs[0], chs[0], dropout=dropout),
        )

        self.down1 = ResidualSEBlock(chs[0], chs[1], stride=2, dropout=dropout)
        self.down2 = ResidualSEBlock(chs[1], chs[2], stride=2, dropout=dropout)
        self.down3 = ResidualSEBlock(chs[2], chs[3], stride=2, dropout=dropout)
        self.bottleneck = MultiScaleContextBlock(chs[3], dropout=dropout)

        self.up2 = UpBlock(chs[3], chs[2], chs[2], dropout=dropout)
        self.up1 = UpBlock(chs[2], chs[1], chs[1], dropout=dropout)
        self.up0 = UpBlock(chs[1], chs[0], chs[0], dropout=dropout)

        self.main_head = nn.Conv2d(chs[0], 1, kernel_size=1)
        self.aux_y_new = aux_y_new
        self.new_head = nn.Conv2d(chs[0], 1, kernel_size=1) if aux_y_new else None
        self.ds_head_u2 = nn.Conv2d(chs[2], 1, kernel_size=1)
        self.ds_head_u1 = nn.Conv2d(chs[1], 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        static_context, dynamic = self.fs.split_input_tensor(x)
        temporal_fused, temporal_weights = self.temporal_encoder(dynamic)
        fused_input = torch.cat([static_context, temporal_fused], dim=1)

        s0 = self.fusion(fused_input)
        s1 = self.down1(s0)
        s2 = self.down2(s1)
        s3 = self.down3(s2)
        b = self.bottleneck(s3)
        u2 = self.up2(b, s2)
        u1 = self.up1(u2, s1)
        u0 = self.up0(u1, s0)

        out = {
            "y_active_logits": self.main_head(u0),
            "aux_active_logits": [self.ds_head_u2(u2), self.ds_head_u1(u1)],
            "temporal_weights": temporal_weights,
        }
        if self.aux_y_new and self.new_head is not None:
            out["y_new_logits"] = self.new_head(u0)
        return out


# -----------------------------------------------------------------------------
# Losses and metrics
# -----------------------------------------------------------------------------

def masked_bce_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    pos_weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none", pos_weight=pos_weight)
    loss = loss * mask
    denom = mask.sum().clamp_min(1.0)
    return loss.sum() / denom


def masked_soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    prob = torch.sigmoid(logits) * mask
    target = target * mask
    intersection = (prob * target).sum(dim=(1, 2, 3))
    denom = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice = (2.0 * intersection + eps) / (denom + eps)
    return 1.0 - dice.mean()


def masked_focal_tversky_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    alpha: float = 0.30,
    beta: float = 0.70,
    gamma: float = 1.33,
    eps: float = 1e-6,
) -> torch.Tensor:
    prob = torch.sigmoid(logits) * mask
    target = target * mask
    tp = (prob * target).sum(dim=(1, 2, 3))
    fp = (prob * (1.0 - target)).sum(dim=(1, 2, 3))
    fn = ((1.0 - prob) * target).sum(dim=(1, 2, 3))
    tversky = (tp + eps) / (tp + alpha * fp + beta * fn + eps)
    return torch.pow(1.0 - tversky, gamma).mean()


@dataclass
class LossConfig:
    bce_weight: float = 0.45
    dice_weight: float = 0.25
    tversky_weight: float = 0.30
    tversky_alpha: float = 0.30
    tversky_beta: float = 0.70
    tversky_gamma: float = 1.33
    deep_supervision_weight: float = 0.20


def combined_segmentation_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    pos_weight: Optional[torch.Tensor],
    cfg: LossConfig,
) -> torch.Tensor:
    loss = 0.0
    if cfg.bce_weight > 0:
        loss = loss + cfg.bce_weight * masked_bce_loss(logits, target, mask, pos_weight)
    if cfg.dice_weight > 0:
        loss = loss + cfg.dice_weight * masked_soft_dice_loss(logits, target, mask)
    if cfg.tversky_weight > 0:
        loss = loss + cfg.tversky_weight * masked_focal_tversky_loss(
            logits,
            target,
            mask,
            alpha=cfg.tversky_alpha,
            beta=cfg.tversky_beta,
            gamma=cfg.tversky_gamma,
        )
    return loss


def compute_total_loss(
    outputs: Dict[str, torch.Tensor],
    y_active: torch.Tensor,
    y_valid: torch.Tensor,
    y_new: torch.Tensor,
    y_new_valid: torch.Tensor,
    active_pos_weight: torch.Tensor,
    new_pos_weight: torch.Tensor,
    aux_y_new_weight: float,
    loss_cfg: LossConfig,
) -> torch.Tensor:
    loss = combined_segmentation_loss(outputs["y_active_logits"], y_active, y_valid, active_pos_weight, loss_cfg)

    ds_logits = outputs.get("aux_active_logits", [])
    if ds_logits:
        ds_weights = [loss_cfg.deep_supervision_weight, loss_cfg.deep_supervision_weight * 0.5]
        for aux_w, aux_logits in zip(ds_weights, ds_logits):
            aux_logits = F.interpolate(aux_logits, size=y_active.shape[-2:], mode="bilinear", align_corners=False)
            loss = loss + aux_w * combined_segmentation_loss(aux_logits, y_active, y_valid, active_pos_weight, loss_cfg)

    if aux_y_new_weight > 0.0 and "y_new_logits" in outputs:
        loss = loss + aux_y_new_weight * combined_segmentation_loss(
            outputs["y_new_logits"], y_new, y_new_valid, new_pos_weight, loss_cfg
        )
    return loss


@torch.no_grad()
def accumulate_binary_segmentation_stats(
    probs: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    threshold: float,
) -> Dict[str, torch.Tensor]:
    pred = (probs >= threshold).float()
    pred = pred * mask
    target = target * mask

    tp = (pred * target).sum()
    fp = (pred * (1.0 - target) * mask).sum()
    fn = ((1.0 - pred) * target * mask).sum()
    tn = ((1.0 - pred) * (1.0 - target) * mask).sum()
    valid = mask.sum()
    pred_pos = pred.sum()
    target_pos = target.sum()
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "valid": valid,
        "pred_pos": pred_pos,
        "target_pos": target_pos,
    }


def finalize_binary_stats(stats: Dict[str, float], eps: float = 1e-8) -> Dict[str, float]:
    tp = stats["tp"]
    fp = stats["fp"]
    fn = stats["fn"]
    tn = stats["tn"]
    valid = stats["valid"]
    dice = (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    specificity = (tn + eps) / (tn + fp + eps)
    prevalence = (stats["target_pos"] + eps) / (valid + eps)
    pred_positive_rate = (stats["pred_pos"] + eps) / (valid + eps)
    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "prevalence": float(prevalence),
        "pred_positive_rate": float(pred_positive_rate),
        "valid_pixels": float(valid),
    }


def merge_stats_dicts(stat_list: Iterable[Dict[str, torch.Tensor]]) -> Dict[str, float]:
    merged = {k: 0.0 for k in ["tp", "fp", "fn", "tn", "valid", "pred_pos", "target_pos"]}
    for st in stat_list:
        for k in merged:
            merged[k] += float(st[k].item())
    return merged


class ThresholdGridAccumulator:
    def __init__(self, thresholds: Sequence[float], device: torch.device):
        self.thresholds = [float(t) for t in thresholds]
        self.device = device
        self.stats = [
            {k: torch.tensor(0.0, dtype=torch.float64, device=device) for k in ["tp", "fp", "fn", "tn", "valid", "pred_pos", "target_pos"]}
            for _ in self.thresholds
        ]

    @torch.no_grad()
    def update(self, probs: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> None:
        probs = probs.detach()
        target = target.detach()
        mask = mask.detach()
        for i, thr in enumerate(self.thresholds):
            st = accumulate_binary_segmentation_stats(probs, target, mask, threshold=thr)
            for k in self.stats[i]:
                self.stats[i][k] += st[k].double()

    def finalize(self) -> Dict[str, object]:
        reduced_rows: List[Tuple[float, Dict[str, float]]] = []
        for thr, stat_dict in zip(self.thresholds, self.stats):
            vec = torch.stack([stat_dict[k] for k in ["tp", "fp", "fn", "tn", "valid", "pred_pos", "target_pos"]]).to(self.device)
            all_reduce_tensor(vec)
            metrics = finalize_binary_stats(
                {
                    "tp": float(vec[0].item()),
                    "fp": float(vec[1].item()),
                    "fn": float(vec[2].item()),
                    "tn": float(vec[3].item()),
                    "valid": float(vec[4].item()),
                    "pred_pos": float(vec[5].item()),
                    "target_pos": float(vec[6].item()),
                }
            )
            reduced_rows.append((thr, metrics))

        best_thr, best_metrics = max(reduced_rows, key=lambda x: x[1]["dice"])

        recalls = np.array([row[1]["recall"] for row in reduced_rows], dtype=np.float64)
        precisions = np.array([row[1]["precision"] for row in reduced_rows], dtype=np.float64)
        order = np.argsort(recalls)
        recalls = recalls[order]
        precisions = precisions[order]
        precisions = np.maximum.accumulate(precisions[::-1])[::-1]
        pr_auc = float(np.trapz(precisions, recalls))

        return {
            "best_threshold": float(best_thr),
            "best_metrics": best_metrics,
            "approx_pr_auc": pr_auc,
            "threshold_rows": [
                {"threshold": float(thr), **metrics} for thr, metrics in reduced_rows
            ],
        }


# -----------------------------------------------------------------------------
# EMA
# -----------------------------------------------------------------------------

class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = float(decay)
        self.shadow: Dict[str, torch.Tensor] = {}
        self.backup: Optional[Dict[str, torch.Tensor]] = None
        for k, v in model.state_dict().items():
            self.shadow[k] = v.detach().clone()

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        model_state = model.state_dict()
        for k, v in model_state.items():
            if k not in self.shadow:
                self.shadow[k] = v.detach().clone()
                continue
            if torch.is_floating_point(v):
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)
            else:
                self.shadow[k] = v.detach().clone()

    @torch.no_grad()
    def apply_to(self, model: nn.Module) -> None:
        self.backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow, strict=True)

    @torch.no_grad()
    def restore(self, model: nn.Module) -> None:
        if self.backup is not None:
            model.load_state_dict(self.backup, strict=True)
            self.backup = None

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v.clone() for k, v in self.shadow.items()}

    def load_state_dict(self, state: Dict[str, torch.Tensor]) -> None:
        self.shadow = {k: v.clone() for k, v in state.items()}


# -----------------------------------------------------------------------------
# Training / evaluation loops
# -----------------------------------------------------------------------------


def create_loader(
    dataset: Dataset,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    drop_last: bool,
    sample_weights: Optional[np.ndarray] = None,
) -> Tuple[DataLoader, Optional[object]]:
    sampler: Optional[object] = None
    if is_distributed():
        if sample_weights is not None and shuffle:
            log("Balanced sampling is disabled in distributed mode; falling back to DistributedSampler.")
        sampler = DistributedSampler(dataset, shuffle=shuffle, drop_last=drop_last)
        shuffle = False
    else:
        if sample_weights is not None and shuffle:
            weights_t = torch.as_tensor(sample_weights, dtype=torch.double)
            sampler = WeightedRandomSampler(weights_t, num_samples=len(weights_t), replacement=True)
            shuffle = False
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
        drop_last=drop_last,
    )
    return loader, sampler


@dataclass
class EpochResult:
    loss: float
    active_metrics: Dict[str, float]
    new_metrics: Optional[Dict[str, float]] = None
    active_sweep: Optional[Dict[str, object]] = None
    new_sweep: Optional[Dict[str, object]] = None
    active_calibration: Optional[Dict[str, float]] = None
    new_calibration: Optional[Dict[str, float]] = None


def reduce_epoch_loss(running_loss: float, n_batches: int, device: torch.device) -> float:
    loss_tensor = torch.tensor([running_loss, n_batches], dtype=torch.float64, device=device)
    all_reduce_tensor(loss_tensor)
    return float(loss_tensor[0].item() / max(loss_tensor[1].item(), 1.0))


def finalize_reduced_stats(stat_list: List[Dict[str, torch.Tensor]], device: torch.device) -> Dict[str, float]:
    merged = merge_stats_dicts(stat_list)
    tensor = torch.tensor(
        [merged[k] for k in ["tp", "fp", "fn", "tn", "valid", "pred_pos", "target_pos"]],
        dtype=torch.float64,
        device=device,
    )
    all_reduce_tensor(tensor)
    return finalize_binary_stats(
        {
            "tp": float(tensor[0].item()),
            "fp": float(tensor[1].item()),
            "fn": float(tensor[2].item()),
            "tn": float(tensor[3].item()),
            "valid": float(tensor[4].item()),
            "pred_pos": float(tensor[5].item()),
            "target_pos": float(tensor[6].item()),
        }
    )


class CalibrationAccumulator:
    def __init__(self, num_bins: int, device: torch.device):
        self.num_bins = int(max(2, num_bins))
        self.device = device
        self.count = torch.zeros(self.num_bins, dtype=torch.float64, device=device)
        self.prob_sum = torch.zeros(self.num_bins, dtype=torch.float64, device=device)
        self.target_sum = torch.zeros(self.num_bins, dtype=torch.float64, device=device)
        self.brier_sum = torch.tensor(0.0, dtype=torch.float64, device=device)
        self.total = torch.tensor(0.0, dtype=torch.float64, device=device)

    @torch.no_grad()
    def update(self, probs: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> None:
        valid = mask > 0.5
        if not bool(valid.any()):
            return
        p = probs[valid].reshape(-1).double()
        t = target[valid].reshape(-1).double()
        self.brier_sum += torch.square(p - t).sum()
        self.total += float(p.numel())
        bin_idx = torch.clamp((p * self.num_bins).long(), min=0, max=self.num_bins - 1)
        ones = torch.ones_like(p, dtype=torch.float64)
        self.count += torch.bincount(bin_idx, weights=ones, minlength=self.num_bins)
        self.prob_sum += torch.bincount(bin_idx, weights=p, minlength=self.num_bins)
        self.target_sum += torch.bincount(bin_idx, weights=t, minlength=self.num_bins)

    def finalize(self) -> Dict[str, float]:
        count = self.count.clone()
        prob_sum = self.prob_sum.clone()
        target_sum = self.target_sum.clone()
        brier_sum = self.brier_sum.clone()
        total = self.total.clone()
        all_reduce_tensor(count)
        all_reduce_tensor(prob_sum)
        all_reduce_tensor(target_sum)
        all_reduce_tensor(brier_sum)
        all_reduce_tensor(total)

        total_count = float(total.item())
        if total_count <= 0:
            return {"brier": float("nan"), "ece": float("nan"), "mce": float("nan"), "valid_pixels": 0.0}

        nonzero = count > 0
        avg_prob = torch.zeros_like(prob_sum)
        avg_target = torch.zeros_like(target_sum)
        avg_prob[nonzero] = prob_sum[nonzero] / count[nonzero]
        avg_target[nonzero] = target_sum[nonzero] / count[nonzero]
        abs_gap = torch.abs(avg_prob - avg_target)
        ece = float(((count / max(total_count, 1.0)) * abs_gap).sum().item())
        mce = float(abs_gap[nonzero].max().item()) if bool(nonzero.any()) else 0.0
        brier = float(brier_sum.item() / max(total_count, 1.0))
        return {
            "brier": brier,
            "ece": ece,
            "mce": mce,
            "valid_pixels": total_count,
        }


@torch.no_grad()
def per_sample_binary_counts(
    probs: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    threshold: float,
) -> Dict[str, torch.Tensor]:
    pred = (probs >= threshold).float() * mask
    target = target * mask
    dims = (1, 2, 3)
    tp = (pred * target).sum(dim=dims)
    fp = (pred * (1.0 - target) * mask).sum(dim=dims)
    fn = ((1.0 - pred) * target * mask).sum(dim=dims)
    tn = ((1.0 - pred) * (1.0 - target) * mask).sum(dim=dims)
    valid = mask.sum(dim=dims)
    pred_pos = pred.sum(dim=dims)
    target_pos = target.sum(dim=dims)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "valid": valid,
        "pred_pos": pred_pos,
        "target_pos": target_pos,
    }


def build_train_sample_weights(train_df: pd.DataFrame) -> Optional[np.ndarray]:
    required_cols = {"active_now_pixels", "active_next_pixels"}
    if not required_cols.issubset(set(train_df.columns)):
        return None
    activity_now = np.asarray(train_df["active_now_pixels"], dtype=np.float64)
    activity_next = np.asarray(train_df["active_next_pixels"], dtype=np.float64)
    activity = np.maximum(activity_now, activity_next)
    growth = np.maximum(activity_next - activity_now, 0.0)
    weights = 1.0 + 0.25 * np.sqrt(activity + 1.0) + 0.15 * np.sqrt(growth + 1.0)
    if "y_valid_fraction" in train_df.columns:
        weights *= np.clip(np.asarray(train_df["y_valid_fraction"], dtype=np.float64), 0.70, 1.0)
    if "sample_center_source" in train_df.columns:
        center_bonus = np.where(np.asarray(train_df["sample_center_source"].astype(str)) == "history_weighted_modis_centroid", 1.0, 0.95)
        weights *= center_bonus
    weights = weights / max(weights.mean(), 1e-8)
    weights = np.clip(weights, 0.35, 4.0)
    return weights.astype(np.float64)



def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    epochs: int,
    warmup_epochs: int,
    min_lr_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup_epochs = max(int(warmup_epochs), 0)
    epochs = max(int(epochs), 1)
    min_lr_ratio = float(min_lr_ratio)

    def lr_lambda(epoch: int) -> float:
        if warmup_epochs > 0 and epoch < warmup_epochs:
            return float(epoch + 1) / float(max(warmup_epochs, 1))
        if epochs <= warmup_epochs:
            return 1.0
        progress = (epoch - warmup_epochs) / float(max(epochs - warmup_epochs - 1, 1))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    device: torch.device,
    active_pos_weight: torch.Tensor,
    new_pos_weight: torch.Tensor,
    aux_y_new_weight: float,
    loss_cfg: LossConfig,
    grad_clip_norm: float,
    epoch: int,
    sampler: Optional[object] = None,
    ema: Optional[ModelEMA] = None,
    report_threshold: float = 0.5,
) -> EpochResult:
    if isinstance(sampler, DistributedSampler):
        sampler.set_epoch(epoch)

    model.train()
    running_loss = 0.0
    n_batches = 0
    active_stats_list: List[Dict[str, torch.Tensor]] = []
    new_stats_list: List[Dict[str, torch.Tensor]] = []

    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        y_active = batch["y_active"].to(device, non_blocking=True)
        y_valid = batch["y_valid"].to(device, non_blocking=True)
        y_new = batch["y_new"].to(device, non_blocking=True)
        y_new_valid = batch["y_new_valid"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=torch.cuda.is_available()):
            outputs = model(x)
            loss = compute_total_loss(
                outputs,
                y_active,
                y_valid,
                y_new,
                y_new_valid,
                active_pos_weight,
                new_pos_weight,
                aux_y_new_weight,
                loss_cfg,
            )

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        if grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(unwrap_model(model).parameters(), max_norm=grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()
        if ema is not None:
            ema.update(unwrap_model(model))

        running_loss += float(loss.detach().item())
        n_batches += 1

        probs_active = torch.sigmoid(outputs["y_active_logits"].detach())
        active_stats_list.append(accumulate_binary_segmentation_stats(probs_active, y_active, y_valid, threshold=report_threshold))
        if aux_y_new_weight > 0.0 and "y_new_logits" in outputs:
            probs_new = torch.sigmoid(outputs["y_new_logits"].detach())
            new_stats_list.append(accumulate_binary_segmentation_stats(probs_new, y_new, y_new_valid, threshold=report_threshold))

    epoch_loss = reduce_epoch_loss(running_loss, n_batches, device)
    active_final = finalize_reduced_stats(active_stats_list, device)
    new_final = finalize_reduced_stats(new_stats_list, device) if new_stats_list else None
    return EpochResult(loss=epoch_loss, active_metrics=active_final, new_metrics=new_final)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    active_pos_weight: torch.Tensor,
    new_pos_weight: torch.Tensor,
    aux_y_new_weight: float,
    loss_cfg: LossConfig,
    active_threshold: float = 0.5,
    new_threshold: float = 0.5,
    sweep_thresholds: Optional[Sequence[float]] = None,
    calibration_bins: int = 15,
) -> EpochResult:
    model.eval()
    running_loss = 0.0
    n_batches = 0
    active_stats_list: List[Dict[str, torch.Tensor]] = []
    new_stats_list: List[Dict[str, torch.Tensor]] = []
    active_sweeper = ThresholdGridAccumulator(sweep_thresholds, device) if sweep_thresholds is not None else None
    new_sweeper = ThresholdGridAccumulator(sweep_thresholds, device) if (sweep_thresholds is not None and aux_y_new_weight > 0.0) else None
    active_calibrator = CalibrationAccumulator(calibration_bins, device)
    new_calibrator = CalibrationAccumulator(calibration_bins, device) if aux_y_new_weight > 0.0 else None

    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        y_active = batch["y_active"].to(device, non_blocking=True)
        y_valid = batch["y_valid"].to(device, non_blocking=True)
        y_new = batch["y_new"].to(device, non_blocking=True)
        y_new_valid = batch["y_new_valid"].to(device, non_blocking=True)

        with autocast(enabled=torch.cuda.is_available()):
            outputs = model(x)
            loss = compute_total_loss(
                outputs,
                y_active,
                y_valid,
                y_new,
                y_new_valid,
                active_pos_weight,
                new_pos_weight,
                aux_y_new_weight,
                loss_cfg,
            )

        running_loss += float(loss.item())
        n_batches += 1

        probs_active = torch.sigmoid(outputs["y_active_logits"])
        active_stats_list.append(accumulate_binary_segmentation_stats(probs_active, y_active, y_valid, threshold=active_threshold))
        active_calibrator.update(probs_active, y_active, y_valid)
        if active_sweeper is not None:
            active_sweeper.update(probs_active, y_active, y_valid)

        if aux_y_new_weight > 0.0 and "y_new_logits" in outputs:
            probs_new = torch.sigmoid(outputs["y_new_logits"])
            new_stats_list.append(accumulate_binary_segmentation_stats(probs_new, y_new, y_new_valid, threshold=new_threshold))
            if new_calibrator is not None:
                new_calibrator.update(probs_new, y_new, y_new_valid)
            if new_sweeper is not None:
                new_sweeper.update(probs_new, y_new, y_new_valid)

    epoch_loss = reduce_epoch_loss(running_loss, n_batches, device)
    active_final = finalize_reduced_stats(active_stats_list, device)
    new_final = finalize_reduced_stats(new_stats_list, device) if new_stats_list else None
    return EpochResult(
        loss=epoch_loss,
        active_metrics=active_final,
        new_metrics=new_final,
        active_sweep=active_sweeper.finalize() if active_sweeper is not None else None,
        new_sweep=new_sweeper.finalize() if new_sweeper is not None else None,
        active_calibration=active_calibrator.finalize(),
        new_calibration=new_calibrator.finalize() if new_calibrator is not None else None,
    )


@torch.no_grad()
def evaluate_baselines(
    loader: DataLoader,
    device: torch.device,
    thresholds: Sequence[float],
    calibration_bins: int,
    dilation_kernel: int = 3,
) -> Dict[str, object]:
    persistence_stats_active: List[Dict[str, torch.Tensor]] = []
    dilation_stats_active: List[Dict[str, torch.Tensor]] = []
    persistence_stats_new: List[Dict[str, torch.Tensor]] = []

    persistence_active_sweeper = ThresholdGridAccumulator(thresholds, device)
    dilation_active_sweeper = ThresholdGridAccumulator(thresholds, device)
    persistence_new_sweeper = ThresholdGridAccumulator(thresholds, device)

    persistence_active_cal = CalibrationAccumulator(calibration_bins, device)
    dilation_active_cal = CalibrationAccumulator(calibration_bins, device)
    persistence_new_cal = CalibrationAccumulator(calibration_bins, device)

    for batch in loader:
        current_fire = batch["current_fire"].to(device, non_blocking=True)
        y_active = batch["y_active"].to(device, non_blocking=True)
        y_valid = batch["y_valid"].to(device, non_blocking=True)
        y_new = batch["y_new"].to(device, non_blocking=True)
        y_new_valid = batch["y_new_valid"].to(device, non_blocking=True)

        persistence = current_fire
        pad = dilation_kernel // 2
        dilation = F.max_pool2d(current_fire, kernel_size=dilation_kernel, stride=1, padding=pad)

        persistence_stats_active.append(accumulate_binary_segmentation_stats(persistence, y_active, y_valid, threshold=0.5))
        dilation_stats_active.append(accumulate_binary_segmentation_stats(dilation, y_active, y_valid, threshold=0.5))
        persistence_stats_new.append(accumulate_binary_segmentation_stats(persistence, y_new, y_new_valid, threshold=0.5))

        persistence_active_sweeper.update(persistence, y_active, y_valid)
        dilation_active_sweeper.update(dilation, y_active, y_valid)
        persistence_new_sweeper.update(persistence, y_new, y_new_valid)

        persistence_active_cal.update(persistence, y_active, y_valid)
        dilation_active_cal.update(dilation, y_active, y_valid)
        persistence_new_cal.update(persistence, y_new, y_new_valid)

    return {
        "persistence_active": finalize_reduced_stats(persistence_stats_active, device),
        "persistence_active_sweep": persistence_active_sweeper.finalize(),
        "persistence_active_calibration": persistence_active_cal.finalize(),
        "dilation_active": finalize_reduced_stats(dilation_stats_active, device),
        "dilation_active_sweep": dilation_active_sweeper.finalize(),
        "dilation_active_calibration": dilation_active_cal.finalize(),
        "persistence_new": finalize_reduced_stats(persistence_stats_new, device),
        "persistence_new_sweep": persistence_new_sweeper.finalize(),
        "persistence_new_calibration": persistence_new_cal.finalize(),
    }


@torch.no_grad()
def export_split_diagnostics(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    split_name: str,
    out_dir: Path,
    active_threshold: float,
    new_threshold: float,
) -> None:
    if is_distributed():
        log(f"Skipping detailed exports for {split_name} in distributed mode.")
        return

    model.eval()
    sample_rows: List[Dict[str, object]] = []
    event_active: DefaultDict[str, Dict[str, float]] = defaultdict(lambda: {k: 0.0 for k in ["tp", "fp", "fn", "tn", "valid", "pred_pos", "target_pos"]})
    event_new: DefaultDict[str, Dict[str, float]] = defaultdict(lambda: {k: 0.0 for k in ["tp", "fp", "fn", "tn", "valid", "pred_pos", "target_pos"]})

    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        y_active = batch["y_active"].to(device, non_blocking=True)
        y_valid = batch["y_valid"].to(device, non_blocking=True)
        y_new = batch["y_new"].to(device, non_blocking=True)
        y_new_valid = batch["y_new_valid"].to(device, non_blocking=True)

        outputs = model(x)
        probs_active = torch.sigmoid(outputs["y_active_logits"])
        probs_new = torch.sigmoid(outputs["y_new_logits"]) if "y_new_logits" in outputs else None

        active_counts = per_sample_binary_counts(probs_active, y_active, y_valid, threshold=active_threshold)
        new_counts = per_sample_binary_counts(probs_new, y_new, y_new_valid, threshold=new_threshold) if probs_new is not None else None

        bsz = x.shape[0]
        for i in range(bsz):
            event_id = batch["event_id"][i]
            sample_id = batch["sample_id"][i]
            t_date = batch["t_date"][i]
            a_stats = {k: float(active_counts[k][i].item()) for k in active_counts}
            a_metrics = finalize_binary_stats(a_stats)
            active_mean_prob = float((probs_active[i] * y_valid[i]).sum().item() / max(float(y_valid[i].sum().item()), 1.0))

            row = {
                "split": split_name,
                "event_id": event_id,
                "sample_id": sample_id,
                "t_date": t_date,
                "active_mean_prob_valid": active_mean_prob,
                "active_tp": a_stats["tp"],
                "active_fp": a_stats["fp"],
                "active_fn": a_stats["fn"],
                "active_valid": a_stats["valid"],
                "active_dice": a_metrics["dice"],
                "active_iou": a_metrics["iou"],
                "active_precision": a_metrics["precision"],
                "active_recall": a_metrics["recall"],
            }
            for k in event_active[event_id]:
                event_active[event_id][k] += a_stats[k]

            if new_counts is not None and probs_new is not None:
                n_stats = {k: float(new_counts[k][i].item()) for k in new_counts}
                n_metrics = finalize_binary_stats(n_stats)
                new_mean_prob = float((probs_new[i] * y_new_valid[i]).sum().item() / max(float(y_new_valid[i].sum().item()), 1.0))
                row.update(
                    {
                        "new_mean_prob_valid": new_mean_prob,
                        "new_tp": n_stats["tp"],
                        "new_fp": n_stats["fp"],
                        "new_fn": n_stats["fn"],
                        "new_valid": n_stats["valid"],
                        "new_dice": n_metrics["dice"],
                        "new_iou": n_metrics["iou"],
                        "new_precision": n_metrics["precision"],
                        "new_recall": n_metrics["recall"],
                    }
                )
                for k in event_new[event_id]:
                    event_new[event_id][k] += n_stats[k]
            sample_rows.append(row)

    sample_df = pd.DataFrame(sample_rows)
    sample_df.to_csv(out_dir / f"{split_name}_sample_metrics.csv", index=False)

    event_rows: List[Dict[str, object]] = []
    for event_id in sorted(event_active.keys()):
        a_metrics = finalize_binary_stats(event_active[event_id])
        row = {"split": split_name, "event_id": event_id}
        row.update({f"active_{k}": v for k, v in a_metrics.items()})
        if event_id in event_new and event_new[event_id]["valid"] > 0:
            n_metrics = finalize_binary_stats(event_new[event_id])
            row.update({f"new_{k}": v for k, v in n_metrics.items()})
        event_rows.append(row)
    pd.DataFrame(event_rows).to_csv(out_dir / f"{split_name}_event_metrics.csv", index=False)


# -----------------------------------------------------------------------------
# I/O helpers
# -----------------------------------------------------------------------------

def save_json(obj: Dict[str, object], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def save_checkpoint(state: Dict[str, object], path: Path) -> None:
    torch.save(state, path)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a stronger temporal-fusion U-Net on the wildfire dataset.")
    p.add_argument("--dataset-root", type=str, required=True)
    p.add_argument("--experiment-root", type=str, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-ratio", type=float, default=0.70)
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--test-ratio", type=float, default=0.15)
    p.add_argument("--external-split-csv", type=str, default="")
    p.add_argument("--overwrite-splits", action="store_true")
    p.add_argument("--overwrite-stats", action="store_true")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--base-channels", type=int, default=40)
    p.add_argument("--temporal-embed-channels", type=int, default=24)
    p.add_argument("--dropout", type=float, default=0.10)
    p.add_argument("--aux-y-new-weight", type=float, default=0.20)
    p.add_argument("--patience", type=int, default=14)
    p.add_argument("--target", type=str, default="y_active", choices=["y_active"])
    p.add_argument("--no-deterministic", action="store_true")
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--warmup-epochs", type=int, default=4)
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--grad-clip-norm", type=float, default=1.0)
    p.add_argument("--deep-supervision-weight", type=float, default=0.20)
    p.add_argument("--bce-weight", type=float, default=0.45)
    p.add_argument("--dice-weight", type=float, default=0.25)
    p.add_argument("--tversky-weight", type=float, default=0.30)
    p.add_argument("--tversky-alpha", type=float, default=0.30)
    p.add_argument("--tversky-beta", type=float, default=0.70)
    p.add_argument("--tversky-gamma", type=float, default=1.33)
    p.add_argument("--threshold-min", type=float, default=0.10)
    p.add_argument("--threshold-max", type=float, default=0.90)
    p.add_argument("--threshold-count", type=int, default=33)
    p.add_argument("--selection-metric", type=str, default="active_dice", choices=["active_dice", "composite"])
    p.add_argument("--selection-new-weight", type=float, default=0.0)
    p.add_argument("--calibration-bins", type=int, default=15)
    p.add_argument("--disable-balanced-sampling", action="store_true")
    return p.parse_args()



def main() -> None:
    args = parse_args()
    setup_distributed()
    rank = get_rank()

    seed_everything(args.seed, deterministic=not args.no_deterministic)

    dataset_root = Path(args.dataset_root).resolve()
    experiment_root = Path(args.experiment_root).resolve()
    experiment_root.mkdir(parents=True, exist_ok=True)
    ckpt_dir = experiment_root / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0"))) if torch.cuda.is_available() else torch.device("cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)

    manifest_path = dataset_root / "manifest.csv"
    config_path = dataset_root / "config.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config: {config_path}")

    manifest_df = pd.read_csv(manifest_path)
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    required_manifest_cols = {"event_id", "file_path", "year", "ignition_date"}
    missing_manifest_cols = required_manifest_cols - set(manifest_df.columns)
    if missing_manifest_cols:
        raise RuntimeError(f"Manifest missing required columns: {sorted(missing_manifest_cols)}")

    feature_spec = FeatureSpec(
        static_bands=list(config["static_bands"]),
        per_lag_bands=list(config["per_lag_bands"]),
        time_bands=list(config["time_bands"]),
        label_bands=list(config["label_bands"]),
        history_days=int(config["history_days"]),
        patch_px=int(config["patch_px"]),
    )
    assembler = InputAssembler(feature_spec)

    if args.external_split_csv:
        split_df = load_external_event_splits(Path(args.external_split_csv).resolve())
        if rank == 0:
            log(f"Using external event split file: {args.external_split_csv}")
    else:
        split_df = build_or_load_event_splits(
            manifest_df=manifest_df,
            dataset_root=dataset_root,
            seed=args.seed,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            overwrite=args.overwrite_splits,
        )

    manifest_df = manifest_df.merge(split_df[["event_id", "split"]], on="event_id", how="left", validate="many_to_one")
    if manifest_df["split"].isna().any():
        missing_events = manifest_df.loc[manifest_df["split"].isna(), "event_id"].astype(str).unique().tolist()[:10]
        raise RuntimeError(f"Some samples have no split assignment after merging fire-level splits. Example event_ids: {missing_events}")

    event_split_counts = manifest_df.groupby("event_id")["split"].nunique()
    if (event_split_counts > 1).any():
        bad_events = event_split_counts[event_split_counts > 1].index.tolist()[:10]
        raise RuntimeError(f"Leakage detected: some event_ids appear in multiple splits, e.g. {bad_events}")

    train_df = manifest_df[manifest_df["split"] == "train"].copy()
    val_df = manifest_df[manifest_df["split"] == "val"].copy()
    test_df = manifest_df[manifest_df["split"] == "test"].copy()
    if len(train_df) == 0 or len(val_df) == 0 or len(test_df) == 0:
        raise RuntimeError("At least one split is empty. Adjust split ratios or inspect the manifest.")

    stats_path = experiment_root / "train_stats.json"
    if rank == 0:
        train_stats = compute_train_statistics(train_df, assembler, stats_path, overwrite=args.overwrite_stats)
    barrier()
    with open(stats_path, "r", encoding="utf-8") as f:
        train_stats = json.load(f)

    loss_cfg = LossConfig(
        bce_weight=args.bce_weight,
        dice_weight=args.dice_weight,
        tversky_weight=args.tversky_weight,
        tversky_alpha=args.tversky_alpha,
        tversky_beta=args.tversky_beta,
        tversky_gamma=args.tversky_gamma,
        deep_supervision_weight=args.deep_supervision_weight,
    )

    thresholds = np.linspace(args.threshold_min, args.threshold_max, args.threshold_count).tolist()
    train_sample_weights = None if args.disable_balanced_sampling else build_train_sample_weights(train_df)

    if rank == 0:
        summary = {
            "dataset_root": str(dataset_root),
            "experiment_root": str(experiment_root),
            "n_samples_total": int(len(manifest_df)),
            "n_samples_train": int(len(train_df)),
            "n_samples_val": int(len(val_df)),
            "n_samples_test": int(len(test_df)),
            "n_events_train": int(train_df["event_id"].nunique()),
            "n_events_val": int(val_df["event_id"].nunique()),
            "n_events_test": int(test_df["event_id"].nunique()),
            "input_channels": assembler.input_names,
            "continuous_channel_indices": train_stats["continuous_channel_indices"],
            "active_pos_weight": train_stats["active_pos_weight"],
            "new_pos_weight": train_stats["new_pos_weight"],
            "model_name": "TemporalFusionUNet_spatial_temporal_attention",
            "base_channels": args.base_channels,
            "temporal_embed_channels": args.temporal_embed_channels,
            "ema_decay": args.ema_decay,
            "threshold_grid": thresholds,
            "loss_config": vars(loss_cfg),
            "selection_metric": args.selection_metric,
            "selection_new_weight": args.selection_new_weight,
            "balanced_sampling_enabled": train_sample_weights is not None,
            "calibration_bins": args.calibration_bins,
        }
        save_json(summary, experiment_root / "run_summary.json")
        log(json.dumps(summary, indent=2))

    train_ds = WildfireNPZDataset(train_df, assembler, train_stats, use_aux_y_new=args.aux_y_new_weight > 0.0)
    val_ds = WildfireNPZDataset(val_df, assembler, train_stats, use_aux_y_new=args.aux_y_new_weight > 0.0)
    test_ds = WildfireNPZDataset(test_df, assembler, train_stats, use_aux_y_new=args.aux_y_new_weight > 0.0)

    train_loader, train_sampler = create_loader(
        train_ds,
        args.batch_size,
        args.num_workers,
        shuffle=True,
        drop_last=True,
        sample_weights=train_sample_weights,
    )
    val_loader, _ = create_loader(val_ds, args.batch_size, args.num_workers, shuffle=False, drop_last=False)
    test_loader, _ = create_loader(test_ds, args.batch_size, args.num_workers, shuffle=False, drop_last=False)

    model = TemporalFusionUNet(
        feature_spec=feature_spec,
        base_channels=args.base_channels,
        temporal_embed_channels=args.temporal_embed_channels,
        aux_y_new=args.aux_y_new_weight > 0.0,
        dropout=args.dropout,
    ).to(device)
    if is_distributed():
        model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None, find_unused_parameters=False)

    optimizer = torch.optim.AdamW(unwrap_model(model).parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = build_warmup_cosine_scheduler(optimizer, epochs=args.epochs, warmup_epochs=args.warmup_epochs, min_lr_ratio=args.min_lr_ratio)
    scaler = GradScaler(enabled=torch.cuda.is_available())
    ema = ModelEMA(unwrap_model(model), decay=args.ema_decay) if args.ema_decay > 0 else None

    active_pos_weight = torch.tensor([float(train_stats["active_pos_weight"])], dtype=torch.float32, device=device)
    new_pos_weight = torch.tensor([float(train_stats["new_pos_weight"])], dtype=torch.float32, device=device)

    start_epoch = 0
    best_val_score = -1.0
    best_val_active_threshold = 0.5
    best_val_new_threshold = 0.5
    epochs_no_improve = 0
    history: List[Dict[str, object]] = []

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        unwrap_model(model).load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        scaler.load_state_dict(ckpt["scaler_state"])
        if ema is not None and ckpt.get("ema_state") is not None:
            ema.load_state_dict(ckpt["ema_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_score = float(ckpt.get("best_val_score", -1.0))
        best_val_active_threshold = float(ckpt.get("best_val_active_threshold", 0.5))
        best_val_new_threshold = float(ckpt.get("best_val_new_threshold", 0.5))
        epochs_no_improve = int(ckpt.get("epochs_no_improve", 0))
        if rank == 0:
            log(f"Resumed from checkpoint: {args.resume}")

    for epoch in range(start_epoch, args.epochs):
        train_res = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            active_pos_weight=active_pos_weight,
            new_pos_weight=new_pos_weight,
            aux_y_new_weight=args.aux_y_new_weight,
            loss_cfg=loss_cfg,
            grad_clip_norm=args.grad_clip_norm,
            epoch=epoch,
            sampler=train_sampler,
            ema=ema,
            report_threshold=0.5,
        )

        eval_model = unwrap_model(model)
        if ema is not None:
            ema.apply_to(eval_model)
        val_res = evaluate_model(
            model=eval_model,
            loader=val_loader,
            device=device,
            active_pos_weight=active_pos_weight,
            new_pos_weight=new_pos_weight,
            aux_y_new_weight=args.aux_y_new_weight,
            loss_cfg=loss_cfg,
            active_threshold=0.5,
            new_threshold=0.5,
            sweep_thresholds=thresholds,
            calibration_bins=args.calibration_bins,
        )
        if ema is not None:
            ema.restore(eval_model)

        scheduler.step()

        val_active_tuned = val_res.active_sweep["best_metrics"] if val_res.active_sweep is not None else val_res.active_metrics
        val_new_tuned = val_res.new_sweep["best_metrics"] if val_res.new_sweep is not None else val_res.new_metrics
        selection_score = float(val_active_tuned["dice"])
        if args.selection_metric == "composite" and val_new_tuned is not None:
            selection_score += args.selection_new_weight * float(val_new_tuned["dice"])

        improved = selection_score > best_val_score
        current_active_best_threshold = float(val_res.active_sweep["best_threshold"]) if val_res.active_sweep is not None else 0.5
        current_new_best_threshold = float(val_res.new_sweep["best_threshold"]) if val_res.new_sweep is not None else 0.5
        if improved:
            best_val_score = selection_score
            best_val_active_threshold = current_active_best_threshold
            best_val_new_threshold = current_new_best_threshold
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if rank == 0:
            row = {
                "epoch": epoch,
                "train_loss": train_res.loss,
                "val_loss": val_res.loss,
                "train_active_dice_at_0_5": train_res.active_metrics["dice"],
                "val_active_dice_at_0_5": val_res.active_metrics["dice"],
                "train_active_iou_at_0_5": train_res.active_metrics["iou"],
                "val_active_iou_at_0_5": val_res.active_metrics["iou"],
                "val_active_best_dice": val_active_tuned["dice"],
                "val_active_best_threshold": current_active_best_threshold,
                "val_active_pr_auc_approx": float(val_res.active_sweep["approx_pr_auc"]) if val_res.active_sweep is not None else None,
                "val_active_brier": val_res.active_calibration["brier"] if val_res.active_calibration is not None else None,
                "val_active_ece": val_res.active_calibration["ece"] if val_res.active_calibration is not None else None,
                "lr": optimizer.param_groups[0]["lr"],
                "selection_score": selection_score,
            }
            if train_res.new_metrics is not None and val_res.new_metrics is not None:
                row["train_new_dice_at_0_5"] = train_res.new_metrics["dice"]
                row["val_new_dice_at_0_5"] = val_res.new_metrics["dice"]
                row["val_new_best_dice"] = val_new_tuned["dice"] if val_new_tuned is not None else None
                row["val_new_best_threshold"] = current_new_best_threshold
                row["val_new_pr_auc_approx"] = float(val_res.new_sweep["approx_pr_auc"]) if val_res.new_sweep is not None else None
                row["val_new_brier"] = val_res.new_calibration["brier"] if val_res.new_calibration is not None else None
                row["val_new_ece"] = val_res.new_calibration["ece"] if val_res.new_calibration is not None else None
            history.append(row)
            log(json.dumps(row))

            state = {
                "epoch": epoch,
                "model_state": unwrap_model(model).state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "scaler_state": scaler.state_dict(),
                "ema_state": ema.state_dict() if ema is not None else None,
                "best_val_score": best_val_score,
                "best_val_active_threshold": best_val_active_threshold,
                "best_val_new_threshold": best_val_new_threshold,
                "epochs_no_improve": epochs_no_improve,
                "args": vars(args),
                "feature_input_names": assembler.input_names,
                "threshold_grid": thresholds,
            }
            save_checkpoint(state, ckpt_dir / "last.pt")
            if improved:
                save_checkpoint(state, ckpt_dir / "best.pt")

        if epochs_no_improve >= args.patience:
            if rank == 0:
                log(f"Early stopping at epoch {epoch} after {epochs_no_improve} epochs without improvement.")
            break

    barrier()

    best_ckpt_path = ckpt_dir / "best.pt"
    best_ckpt = torch.load(best_ckpt_path, map_location=device)
    unwrap_model(model).load_state_dict(best_ckpt["model_state"])
    if ema is not None and best_ckpt.get("ema_state") is not None:
        ema.load_state_dict(best_ckpt["ema_state"])
        ema.apply_to(unwrap_model(model))

    val_tuned = evaluate_model(
        model=unwrap_model(model),
        loader=val_loader,
        device=device,
        active_pos_weight=active_pos_weight,
        new_pos_weight=new_pos_weight,
        aux_y_new_weight=args.aux_y_new_weight,
        loss_cfg=loss_cfg,
        active_threshold=0.5,
        new_threshold=0.5,
        sweep_thresholds=thresholds,
        calibration_bins=args.calibration_bins,
    )
    final_active_threshold = float(val_tuned.active_sweep["best_threshold"]) if val_tuned.active_sweep is not None else 0.5
    final_new_threshold = float(val_tuned.new_sweep["best_threshold"]) if val_tuned.new_sweep is not None else 0.5

    val_best = evaluate_model(
        model=unwrap_model(model),
        loader=val_loader,
        device=device,
        active_pos_weight=active_pos_weight,
        new_pos_weight=new_pos_weight,
        aux_y_new_weight=args.aux_y_new_weight,
        loss_cfg=loss_cfg,
        active_threshold=final_active_threshold,
        new_threshold=final_new_threshold,
        sweep_thresholds=thresholds,
        calibration_bins=args.calibration_bins,
    )
    test_best = evaluate_model(
        model=unwrap_model(model),
        loader=test_loader,
        device=device,
        active_pos_weight=active_pos_weight,
        new_pos_weight=new_pos_weight,
        aux_y_new_weight=args.aux_y_new_weight,
        loss_cfg=loss_cfg,
        active_threshold=final_active_threshold,
        new_threshold=final_new_threshold,
        sweep_thresholds=thresholds,
        calibration_bins=args.calibration_bins,
    )
    val_baselines = evaluate_baselines(val_loader, device, thresholds=thresholds, calibration_bins=args.calibration_bins)
    test_baselines = evaluate_baselines(test_loader, device, thresholds=thresholds, calibration_bins=args.calibration_bins)
    test_at_0_5 = evaluate_model(
        model=unwrap_model(model),
        loader=test_loader,
        device=device,
        active_pos_weight=active_pos_weight,
        new_pos_weight=new_pos_weight,
        aux_y_new_weight=args.aux_y_new_weight,
        loss_cfg=loss_cfg,
        active_threshold=0.5,
        new_threshold=0.5,
        sweep_thresholds=thresholds,
        calibration_bins=args.calibration_bins,
    )

    if rank == 0:
        if not is_distributed():
            export_split_diagnostics(unwrap_model(model), val_loader, device, "val", experiment_root, final_active_threshold, final_new_threshold)
            export_split_diagnostics(unwrap_model(model), test_loader, device, "test", experiment_root, final_active_threshold, final_new_threshold)
        results = {
            "best_epoch": int(best_ckpt["epoch"]),
            "selection_score": float(best_ckpt.get("best_val_score", best_val_score)),
            "selection_metric": args.selection_metric,
            "selected_thresholds": {
                "active": final_active_threshold,
                "new": final_new_threshold,
            },
            "best_val_active_at_selected_threshold": val_best.active_metrics,
            "best_test_active_at_selected_threshold": test_best.active_metrics,
            "best_val_new_at_selected_threshold": val_best.new_metrics,
            "best_test_new_at_selected_threshold": test_best.new_metrics,
            "best_val_active_at_0_5": val_tuned.active_metrics,
            "best_test_active_at_0_5": test_at_0_5.active_metrics,
            "best_val_new_at_0_5": val_tuned.new_metrics,
            "best_test_new_at_0_5": test_at_0_5.new_metrics,
            "val_active_calibration": val_best.active_calibration,
            "test_active_calibration": test_best.active_calibration,
            "val_new_calibration": val_best.new_calibration,
            "test_new_calibration": test_best.new_calibration,
            "val_active_sweep": val_best.active_sweep,
            "test_active_sweep": test_best.active_sweep,
            "val_new_sweep": val_best.new_sweep,
            "test_new_sweep": test_best.new_sweep,
            "val_baselines": val_baselines,
            "test_baselines": test_baselines,
        }
        save_json(results, experiment_root / "final_results.json")
        pd.DataFrame(history).to_csv(experiment_root / "training_history.csv", index=False)
        log("Final results:")
        log(json.dumps(results, indent=2))
        log(f"Best checkpoint: {best_ckpt_path}")
        log(f"Experiment outputs written to: {experiment_root}")

    if ema is not None:
        ema.restore(unwrap_model(model))

    cleanup_distributed()


if __name__ == "__main__":
    main()
