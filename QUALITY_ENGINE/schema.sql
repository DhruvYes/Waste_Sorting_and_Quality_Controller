-- ============================================================
-- RECYCLING QUALITY CONTROLLER (RQC) DATABASE AUDIT SCHEMA
-- Database: waste_quality_db
-- ============================================================

CREATE DATABASE IF NOT EXISTS waste_quality_db;
USE waste_quality_db;

-- 1. Main Quality Audit Table
CREATE TABLE IF NOT EXISTS QUALITY_SORTING_AUDIT (
    audit_id INT PRIMARY KEY AUTO_INCREMENT,
    file_name VARCHAR(255) NOT NULL,
    detected_material VARCHAR(50) NOT NULL,
    confidence_score DECIMAL(5, 4) NOT NULL,
    is_recyclable BOOLEAN NOT NULL,
    quality_grade VARCHAR(40) NOT NULL,     -- 'GRADE_A_PREMIUM', 'GRADE_B_SECONDARY', 'REJECTED_HAZARD', 'REJECTED_NON_RECYCLABLE'
    contamination_flag BOOLEAN DEFAULT FALSE,
    co2_saved_kg DECIMAL(6, 3) DEFAULT 0.000,
    action_taken VARCHAR(150),
    time_stamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_material (detected_material),
    INDEX idx_grade (quality_grade),
    INDEX idx_contamination (contamination_flag)
);

-- 2. Stored Analytical View: Hourly Batch Quality Purity Metrics
CREATE OR REPLACE VIEW VW_BATCH_PURITY_METRICS AS
SELECT 
    DATE(time_stamp) AS audit_date,
    HOUR(time_stamp) AS audit_hour,
    COUNT(*) AS total_items_processed,
    SUM(CASE WHEN is_recyclable = TRUE THEN 1 ELSE 0 END) AS recyclable_items,
    ROUND((SUM(CASE WHEN is_recyclable = TRUE THEN 1 ELSE 0 END) / COUNT(*)) * 100, 2) AS batch_purity_percent,
    SUM(CASE WHEN contamination_flag = TRUE THEN 1 ELSE 0 END) AS critical_hazards,
    ROUND(SUM(co2_saved_kg), 2) AS total_co2_offset_kg
FROM QUALITY_SORTING_AUDIT
GROUP BY DATE(time_stamp), HOUR(time_stamp);
