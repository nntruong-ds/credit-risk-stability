"""Đọc configs/config.yaml và đặt seed — mọi module khác đều đi qua đây."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "config.yaml"


def load_config(path: str | Path | None = None) -> dict:
    """Đọc config; mọi đường dẫn trong `paths` được đổi thành Path tuyệt đối theo ROOT.

    Biến môi trường CRS_CONFIG cho phép trỏ sang config khác (dùng trong test).
    """
    path = Path(path or os.environ.get("CRS_CONFIG") or DEFAULT_CONFIG)
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["paths"] = {k: _resolve(v) for k, v in cfg["paths"].items()}
    return cfg


def _resolve(p: str) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def set_seed(seed: int) -> None:
    """Một seed cho mọi nguồn ngẫu nhiên → chạy lại ra đúng kết quả cũ."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
