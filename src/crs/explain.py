"""Giải thích challenger LightGBM bằng TreeSHAP (pred_contrib của LightGBM) — CHỈ trên valid, KHÔNG đọc OOT.

Rà soát PHẦN S: Bước 7 đã tính pred_contrib nhưng chưa trình bày. Ở đây chỉ MÔ TẢ mô hình đã khoá (không chọn lại gì):
  1. biến / nhóm nghiệp vụ nào LightGBM dựa vào nhiều nhất (trung bình |đóng góp| trên log-odds);
  2. so với scorecard: tỷ trọng biên độ điểm theo cùng nhóm nghiệp vụ ("hộp kính" vs "hộp đen");
  3. bảng chéo lý do số 1 của 2 mô hình trên 20% hồ sơ tệ nhất (bản GỘP — thay file theo từng hồ sơ của Bước 7).

  CRS_CONFIG=configs/config_full.yaml python -m crs.explain     (hoặc `make explain`)
"""
from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from crs.audit.leakage import apply_placeholder  # noqa: E402
from crs.config import ROOT  # noqa: E402
from crs.models.benchmark import group_of, top_group  # noqa: E402
from crs.models.scorecard import point_share, reason_codes  # noqa: E402
from crs.oot import _cfg, _models, paths  # noqa: E402
from crs.split import load, view  # noqa: E402

CHUNK = 20_000


def contributions(booster, X: pd.DataFrame) -> pd.DataFrame:
    """TreeSHAP của LightGBM theo lô (bỏ cột cuối = giá trị nền). Tổng mỗi dòng + nền = log-odds của mô hình."""
    parts = [booster.predict(X.iloc[i:i + CHUNK], pred_contrib=True)[:, :-1] for i in range(0, len(X), CHUNK)]
    return pd.DataFrame(np.vstack(parts), columns=X.columns, index=X.index)


def group_share(values: pd.Series, groups: dict[str, str]) -> pd.Series:
    s = values.groupby(pd.Series(groups)).sum()
    return (s / s.sum()).sort_values(ascending=False)


def main() -> None:
    cfg = _cfg()
    P = paths(cfg)
    card, booster, meta, _, _, placeholder = _models(cfg)
    gcfg = yaml.safe_load((ROOT / "configs" / "reason_groups.yaml").read_text(encoding="utf-8"))
    feats, sc = meta["lgbm"]["features"], list(card.binning_process_.variable_names)
    labels = {g["key"]: g["label"] for g in gcfg["groups"]} | {"khac": gcfg.get("other_label", "Khác")}
    facing = {g["key"]: g["customer_facing"] for g in gcfg["groups"]} | {"khac": False}

    X = apply_placeholder(load(cfg, "valid", columns=list(dict.fromkeys(feats + sc)), with_target=False), placeholder)
    contrib = contributions(booster, view(X, feats))
    imp = contrib.abs().mean().sort_values(ascending=False)
    g_lgbm = group_of(feats, gcfg)
    share = pd.DataFrame({"LightGBM (|SHAP|)": group_share(imp, g_lgbm),
                          "Scorecard (biên độ điểm)": group_share(point_share(card), group_of(sc, gcfg))}).fillna(0)
    share.index = [labels.get(k, k) for k in share.index]

    # Lý do số 1 trên 20% hồ sơ có điểm scorecard tệ nhất (như Bước 7) → chỉ lưu bảng GỘP
    score = np.asarray(card.score(view(X, sc)), float)
    worst = score <= np.quantile(score, 0.2)
    ref = pd.read_csv(P["mod"] / "reason_reference.csv", index_col=0)["reference_points"]
    rc = reason_codes(card, view(X, sc).loc[worst], ref, k=1, min_loss=cfg["scorecard"]["reason_min_loss"])
    sc_top = rc["reason_1"].str.replace("Không có thông tin về ", "", regex=False).map(group_of(sc, gcfg))
    lg_top = top_group(contrib.loc[worst], g_lgbm)
    both = sc_top.notna() & lg_top.notna()
    cross = pd.crosstab(sc_top[both].map(labels), lg_top[both].map(labels), margins=True,
                        rownames=["scorecard"], colnames=["lgbm"])
    agree = float((sc_top[both] == lg_top[both]).mean())
    cross.to_csv(P["rep"] / "reason_agreement_crosstab.csv")

    top = imp.head(15)
    demo = share.loc[[labels["nhan_khau"]]] if labels["nhan_khau"] in share.index else None
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    ax[0].barh(top.index[::-1], top.values[::-1], color=["tab:red" if not facing.get(g_lgbm[f], False) else "tab:blue"
                                                         for f in top.index[::-1]])
    ax[0].set_title("LightGBM: 15 biến có |SHAP| trung bình lớn nhất (valid)\nđỏ = nhóm chỉ dùng nội bộ (không gửi khách)")
    ax[0].set_xlabel("trung bình |đóng góp| (log-odds)")
    share.plot.barh(ax=ax[1])
    ax[1].invert_yaxis()
    ax[1].legend(loc="upper right", fontsize=9)
    ax[1].set_title("Tỷ trọng theo nhóm nghiệp vụ\nLightGBM vs scorecard")
    ax[1].set_xlabel("tỷ trọng")
    fig.tight_layout()
    fig.savefig(P["rep"] / "figures" / "12_lgbm_explain.png", dpi=110)
    plt.close(fig)

    L = ["# Giải thích challenger LightGBM (TreeSHAP) — chỉ trên valid, không dùng để chọn lại", "",
         f"Valid tuần 60–74: {len(X):,} hồ sơ. Đóng góp = `pred_contrib` của LightGBM (TreeSHAP, trên log-odds). "
         "Không đọc OOT; mô hình đã khoá ở 8b–9, file này chỉ mô tả.", "",
         "## 15 biến LightGBM dựa vào nhiều nhất", "", "| # | Biến | Nhóm | Gửi khách? | Trung bình \\|SHAP\\| |", "|---:|---|---|:---:|---:|"]
    L += [f"| {i} | `{f}` | {labels.get(g_lgbm[f], g_lgbm[f])} | {'có' if facing.get(g_lgbm[f]) else '**không**'} | {v:.4f} |"
          for i, (f, v) in enumerate(top.items(), 1)]
    L += ["", f"15 biến này chiếm {top.sum() / imp.sum():.0%} tổng |SHAP| của 300 biến.", "",
          "## Tỷ trọng theo nhóm nghiệp vụ", "", "| Nhóm | LightGBM (\\|SHAP\\|) | Scorecard (biên độ điểm) |", "|---|---:|---:|"]
    L += [f"| {k} | {r.iloc[0]:.1%} | {r.iloc[1]:.1%} |" for k, r in share.iterrows()]
    if demo is not None:
        L += ["", f"Nhóm nhân khẩu (tuổi, học vấn, nơi ở… — không gửi khách): LightGBM {demo.iloc[0, 0]:.1%} vs scorecard "
              f"{demo.iloc[0, 1]:.1%}. Cả HAI mô hình dựa khoảng 1/5 vào nhóm này (scorecard còn nhiều hơn) → là câu hỏi chính sách "
              "chung (tuổi, học vấn, thu nhập có được dùng không), không phải lý do riêng để giữ hay đổi champion."]
    L += ["", "## Lý do số 1 của 2 mô hình có trùng nhau? (20% hồ sơ điểm scorecard tệ nhất)", "",
          f"Trùng nhóm lý do số 1: **{agree:.0%}** trên {int(both.sum()):,} hồ sơ (bảng đủ: `reason_agreement_crosstab.csv`, "
          "chỉ số đếm theo nhóm — không lưu kết quả theo từng hồ sơ).", "",
          "Hình: `reports/full/figures/12_lgbm_explain.png`.", "",
          "Giới hạn: SHAP phân bổ dự đoán cho từng biến, **không** phải quan hệ nhân quả; biến tương quan chia nhau đóng góp."]
    out = P["rep"] / "explain_lgbm.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
