"""Real-model tests. Skipped automatically when the model cannot be downloaded."""
import numpy as np
import pytest

from modules.embeddings import EmbeddingError, get_embedder


@pytest.fixture(scope="module")
def real_embedder():
    try:
        return get_embedder()
    except EmbeddingError:
        pytest.skip("Sentence-Transformers model not available (offline).")


def test_shapes_and_normalisation(real_embedder):
    v = real_embedder.embed_documents(["minimum annual turnover", "EMD amount"])
    assert v.shape == (2, real_embedder.dimension)
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-3)


def test_semantic_similarity(real_embedder):
    q = real_embedder.embed_query("How much turnover must the bidder have?")
    docs = real_embedder.embed_documents(
        ["The bidder must have an average annual turnover of Rs 5 crore.", "The weather is sunny today."]
    )
    sims = (docs @ q.T).ravel()
    assert sims[0] > sims[1]


def test_empty_query_rejected(real_embedder):
    with pytest.raises(EmbeddingError):
        real_embedder.embed_query("   ")
