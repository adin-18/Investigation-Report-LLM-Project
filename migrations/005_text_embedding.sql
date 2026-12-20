-- Adds embedding_text to historical_cases.
-- The existing narrative column is the human-readable text shown to the
-- Investigation Agent as retrieved precedent; embedding_text is the compact
-- text actually encoded into the vector index. The split is needed because
-- the narratives share boilerplate sentence structure that dominated the
-- sentence embeddings (mean pairwise cosine similarity 0.892, std 0.050 over
-- a 30-sample check), which would weaken retrieval ranking.

ALTER TABLE historical_cases
ADD COLUMN embedding_text TEXT NULL AFTER narrative;