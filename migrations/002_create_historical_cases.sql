-- historical_cases
-- Confirmed-fraud cases with synthetic narratives, used as the retrieval
-- corpus for the vector index. source_transaction_id is UNIQUE so a case
-- cannot be inserted twice. The generator script separately excludes any
-- transaction that appears in fraud_flags, which the database constraint
-- alone would not prevent.

CREATE TABLE IF NOT EXISTS historical_cases (
    case_id                 BIGINT AUTO_INCREMENT PRIMARY KEY,
    source_transaction_id   BIGINT NOT NULL UNIQUE,
    narrative               TEXT NOT NULL,
    evidence                JSON NOT NULL,
    generation_method       ENUM('template', 'llm') NOT NULL,
    embedding_id            VARCHAR(64) NULL,  -- id in the vector index, set when the case is indexed.
    created_at              TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    INDEX idx_embedding_id (embedding_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
