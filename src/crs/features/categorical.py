"""Cột danh mục (chữ): gộp nhóm hiếm thành OTHER, giữ NULL là NULL.

Quy tắc gộp chỉ HỌC trên tuần train, rồi ÁP cho mọi tuần — để valid/OOT không ảnh hưởng tới
cách xử lý dữ liệu (nếu học trên toàn bộ, thông tin tương lai lọt vào quy tắc → rò rỉ).
"""
from __future__ import annotations

import duckdb

OTHER = "OTHER"


def learn_categories(con: duckdb.DuckDBPyConnection, table: str, cols: list[str],
                     train_weeks: list[int], min_count: int) -> dict[str, list[str]]:
    """{cột: danh sách giá trị xuất hiện ≥ min_count lần trong train}."""
    lo, hi = train_weeks
    kept = {}
    for c in cols:
        rows = con.execute(f"""
            SELECT "{c}" FROM {table}
            WHERE WEEK_NUM BETWEEN {lo} AND {hi} AND "{c}" IS NOT NULL
            GROUP BY 1 HAVING count(*) >= {min_count}
            ORDER BY 1
        """).fetchall()
        kept[c] = [r[0] for r in rows]
    return kept


def apply_sql(col: str, kept: list[str]) -> str:
    """Biểu thức SQL: giá trị phổ biến giữ nguyên, hiếm → OTHER, NULL → NULL."""
    if not kept:
        return f'CASE WHEN "{col}" IS NULL THEN NULL ELSE \'{OTHER}\' END AS "{col}"'
    values = ", ".join("'" + v.replace("'", "''") + "'" for v in kept)
    return (f'CASE WHEN "{col}" IS NULL THEN NULL '
            f'WHEN "{col}" IN ({values}) THEN "{col}" '
            f'ELSE \'{OTHER}\' END AS "{col}"')
