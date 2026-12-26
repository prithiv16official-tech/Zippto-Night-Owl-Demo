-- Q11: How many raw rows have timestamps stamped in UTC?
SELECT
    rows_affected AS raw_utc_timestamp_rows,
    notes
FROM data_cleaning_audit
WHERE step_name = 'convert_utc_to_ist';
