-- fraud_flags
-- Stores the 62,869 flagged transactions produced by notebook 02
-- (flagged_transactions.csv). fraud_probability, predicted_fraud,
-- actual_fraud and duplicate_evidence_flag are real columns so they can be
-- used in WHERE and ORDER BY (for example the top-k cutoff). The 38 numeric
-- and 29 categorical evidence features are kept in one JSON column,
-- "evidence". The V-block features are deliberately not stored.

CREATE TABLE IF NOT EXISTS fraud_flags (
    transaction_id           BIGINT PRIMARY KEY,
    actual_fraud              TINYINT(1) NOT NULL,
    predicted_fraud           TINYINT(1) NOT NULL,
    fraud_probability         DECIMAL(6,5) NOT NULL,
    duplicate_evidence_flag   TINYINT(1) NOT NULL DEFAULT 0,
    high_confidence_tier      TINYINT(1) NOT NULL DEFAULT 0,
    moderate_recall_tier      TINYINT(1) NOT NULL DEFAULT 0,
    extended_tier             TINYINT(1) NOT NULL DEFAULT 0,
    evidence                  JSON NOT NULL,
    created_at                TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    INDEX idx_fraud_probability (fraud_probability DESC),
    INDEX idx_predicted_fraud (predicted_fraud)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
