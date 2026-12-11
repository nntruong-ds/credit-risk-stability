"""Kiểm tra Bước 4 — chia tập theo thời gian — trên bộ dữ liệu giả (tests/conftest.py)."""
import numpy as np
import pandas as pd
import pytest
from conftest import N_CASES

from crs.features.build import META, build
from crs.split import SPLITS, OOTLockedError, feature_columns, load, weeks, write_splits


@pytest.fixture
def cfg_split(cfg, tmp_path):
    cfg["dev_sample_mod"] = None
    build(cfg, gen_dir=tmp_path / "generated")
    write_splits(cfg)
    return cfg


def test_each_case_in_exactly_one_split(cfg_split):
    s = pd.read_parquet(cfg_split["paths"]["features"].with_name("splits.parquet"))
    assert len(s) == N_CASES and s["case_id"].is_unique
    assert set(s["split"]) == set(SPLITS)


def test_splits_follow_weeks_in_config(cfg_split):
    for split in ("train", "valid"):
        df = load(cfg_split, split)
        lo, hi = weeks(cfg_split, split)
        assert df["WEEK_NUM"].between(lo, hi).all()
    train_ids = set(load(cfg_split, "train")["case_id"])
    valid_ids = set(load(cfg_split, "valid")["case_id"])
    assert not train_ids & valid_ids


def test_oot_is_locked(cfg_split):
    with pytest.raises(OOTLockedError):
        load(cfg_split, "oot")
    oot = load(cfg_split, "oot", allow_oot=True)        # chỉ Bước 9 được làm thế này
    assert oot["WEEK_NUM"].min() >= weeks(cfg_split, "oot")[0]


def test_feature_columns_exclude_meta_and_time(cfg_split):
    feats = feature_columns(load(cfg_split, "train"))
    assert not set(feats) & set(META)
    assert "MONTH" not in feats


def test_same_category_codes_in_train_and_valid(cfg_split):
    train, valid = load(cfg_split, "train"), load(cfg_split, "valid")
    assert list(train["cat_0M"].cat.categories) == list(valid["cat_0M"].cat.categories)
    assert train["amount_0A"].dtype == np.float32


def test_batched_loader_equals_reference(cfg_split):
    """Loader theo lô (Bước 8b) phải cho ĐÚNG bảng như cách cũ: .df() rồi đổi kiểu cả bảng."""
    import json
    from pathlib import Path

    import duckdb
    import numpy as np
    import pandas as pd

    from crs.features.build import META
    from crs.features.categorical import OTHER
    from crs.split import load, weeks
    cfg = cfg_split
    lo, hi = weeks(cfg, "valid")
    ref = duckdb.sql(f"SELECT * FROM read_parquet('{cfg['paths']['features']}') "
                     f"WHERE WEEK_NUM BETWEEN {lo} AND {hi} ORDER BY case_id").df()
    kept = json.loads(Path(cfg["paths"]["categorical_map"]).read_text(encoding="utf-8"))
    for c in ref.columns:
        if c in META:
            continue
        if ref[c].dtype == object:
            ref[c] = pd.Categorical(ref[c], categories=list(dict.fromkeys(kept.get(c, []) + [OTHER])))
        else:
            ref[c] = ref[c].astype(np.float32)
    new = load(cfg, "valid")
    pd.testing.assert_frame_equal(ref, new[ref.columns], check_exact=True)
    part = load(cfg, "train", week_range=(10, 20))
    assert part["WEEK_NUM"].between(10, 20).all() and len(part) > 0
