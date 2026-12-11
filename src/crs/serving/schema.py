"""Bước 11 — hợp đồng đầu vào, dựng TỰ ĐỘNG từ danh sách biến của mô hình (không gõ tay 300 tên cột).

- 19 biến scorecard: BẮT BUỘC có khoá (giá trị được phép null = 'biết là thiếu'); quên gửi → 422.
- 281 biến chỉ LightGBM dùng: tuỳ chọn (chỉ để chạy bóng challenger).
- extra="forbid": khoá lạ (gõ sai tên, cột giới tính…) → 422.
"""
from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, create_model

Number = Annotated[float, Field(allow_inf_nan=False)]


def make_models(sc_feats: list[str], all_feats: list[str], categorical: set[str], max_batch: int = 1000):
    fields = {}
    for f in all_feats:
        typ = (str | None) if f in categorical else (Number | None)
        fields[f] = (typ, ...) if f in sc_feats else (typ, None)
    Features = create_model("Features", __config__=ConfigDict(extra="forbid"), **fields)

    class ScoreRequest(BaseModel):
        model_config = ConfigDict(extra="forbid")
        application_id: str = Field(min_length=1, max_length=64)
        features: Features

    class BatchRequest(BaseModel):
        model_config = ConfigDict(extra="forbid")
        items: list[ScoreRequest] = Field(min_length=1, max_length=max_batch)

    return ScoreRequest, BatchRequest
