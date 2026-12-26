-- Q10: How many duplicate order rows did you remove?
SELECT
    rows_affected AS duplicate_rows_removed,
    before_count,
    after_count,
    notes
FROM data_cleaning_audit
WHERE step_name = 'remove_duplicate_orders';
