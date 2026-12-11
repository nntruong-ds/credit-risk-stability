"""Đọc configs/config.yaml và đặt seed — mọi module khác đều đi qua đây."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "config.yaml"
# Thư mục đầu ra mặc định (bản dev). Bản full (Bước 8b) trỏ sang models/full, reports/full… trong config_full.yaml
DEFAULT_OUTPUTS = {"models": "models", "preds": "data/interim/preds_0_74.parquet"}


def config_path() -> Path:
    """File config đang dùng: CRS_CONFIG nếu có (test, bản full), không thì configs/config.yaml."""
    return Path(os.environ.get("CRS_CONFIG") or DEFAULT_CONFIG)


def sample_note(cfg: dict) -> str:
    """Dòng mô tả dữ liệu cho báo cáo."""
    mod = cfg.get("dev_sample_mod")
    return f"Mẫu dev {100 // int(mod)}%" if mod else "Dữ liệu đầy đủ 100%"


def load_config(path: str | Path | None = None) -> dict:
    """Đọc config; mọi đường dẫn trong `paths` được đổi thành Path tuyệt đối theo ROOT.

    Biến môi trường CRS_CONFIG cho phép trỏ sang config khác (dùng trong test).
    """
    path = Path(path or config_path())
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["paths"] = {k: _resolve(v) for k, v in {**DEFAULT_OUTPUTS, **cfg["paths"]}.items()}
    return cfg


def _resolve(p: str) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def set_seed(seed: int) -> None:
    """Một seed cho mọi nguồn ngẫu nhiên → chạy lại ra đúng kết quả cũ."""
    random.seed(seed)
    np.random.seed(seed)
