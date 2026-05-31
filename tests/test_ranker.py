from engine.config.settings import Settings
from engine.core.ranker import DummyRanker
from engine.models import RetrievedItem


def test_dummy_ranker():
    settings = Settings()
    ranker = DummyRanker(settings=settings)

    contexts = [
        RetrievedItem(chunk_id="1", text="A", score=1.0),
        RetrievedItem(chunk_id="2", text="B", score=0.9),
        RetrievedItem(chunk_id="3", text="C", score=0.8),
    ]

    ranked = ranker.rank("query", contexts, top_k=2)
    assert len(ranked) == 2
    assert ranked[0].chunk_id == "1"
    assert ranked[1].chunk_id == "2"
