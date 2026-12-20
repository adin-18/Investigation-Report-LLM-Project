-- ragas_evaluation_results
-- Stores the per-report RAGAS scores (faithfulness, answer relevancy and
-- context precision) for both pipeline types, loaded from
-- evaluation/results/ragas_evaluation.csv.
CREATE TABLE ragas_evaluation_results (
    transaction_id BIGINT NOT NULL,
    pipeline_type VARCHAR(20) NOT NULL,
    faithfulness FLOAT,
    answer_relevancy FLOAT,
    llm_context_precision_without_reference FLOAT,
    attempts INT NOT NULL DEFAULT 1,
    loaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (transaction_id, pipeline_type)
);