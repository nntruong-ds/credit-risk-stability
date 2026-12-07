SELECT *
    FROM read_parquet('d0.parquet') d0
    LEFT JOIN read_parquet('*.parquet') prev1 USING (case_id)
    LEFT JOIN read_parquet('*.parquet') cba1 USING (case_id)
    LEFT JOIN read_parquet('*.parquet') cbb1 USING (case_id)
    LEFT JOIN read_parquet('*.parquet') pers1 USING (case_id)
    LEFT JOIN read_parquet('*.parquet') taxa1 USING (case_id)
    LEFT JOIN read_parquet('*.parquet') taxb1 USING (case_id)
    LEFT JOIN read_parquet('*.parquet') taxc1 USING (case_id)
    LEFT JOIN read_parquet('*.parquet') dep1 USING (case_id)
    LEFT JOIN read_parquet('*.parquet') card1 USING (case_id)
    LEFT JOIN read_parquet('*.parquet') oth1 USING (case_id);
