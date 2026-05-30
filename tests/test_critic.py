from engine.config.settings import Settings
from engine.core.critic import AlwaysApproveCritic, SimpleCritic
from engine.models import DraftAnswer, RetrievedItem

def test_always_approve_critic():
    settings = Settings()
    critic = AlwaysApproveCritic(settings=settings)
    result = critic.evaluate(
        query="What is Iteria?",
        draft=DraftAnswer(text="A test.", citations=[]),
        contexts=[]
    )
    assert result.should_retry is False
    assert result.scores.overall == 1.0

def test_simple_critic():
    settings = Settings()
    critic = SimpleCritic(settings=settings)
    
    contexts = [RetrievedItem(chunk_id="1", text="Iteria is a RAG system.", metadata={}, score=1.0)]
    draft = DraftAnswer(text="Iteria is a RAG system.", citations=[])
    
    result = critic.evaluate(
        query="What is Iteria?",
        draft=draft,
        contexts=contexts
    )
    
    # Simple check to ensure critic logic evaluates basic relevance
    assert result.scores.relevance > 0
