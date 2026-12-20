-- investigation_log
-- One row per investigation report, for both pipeline types.
-- retrieved_case_ids is a JSON array rather than a join table, giving a
-- complete record of what was retrieved for later faithfulness checks.
-- latency_ms is stored directly so per-call latency is available even when
-- several calls fall within the same second.

CREATE TABLE IF NOT EXISTS investigation_log (
    log_id               BIGINT AUTO_INCREMENT PRIMARY KEY,
    transaction_id        BIGINT NOT NULL,
    pipeline_type         ENUM('agentic', 'baseline') NOT NULL,
    retrieved_case_ids    JSON NULL,           -- JSON array of retrieved case ids (same list for both pipelines)
    prompt_text           MEDIUMTEXT NOT NULL,
    report_text           MEDIUMTEXT NOT NULL,
    model_name            VARCHAR(64) NOT NULL,
    latency_ms            INT NOT NULL,
    created_at            TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    INDEX idx_transaction_id (transaction_id),
    INDEX idx_pipeline_type (pipeline_type)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
