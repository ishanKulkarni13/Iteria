from engine.core.engine import build_default_engine
from engine.config.settings import Settings

def test_build_default_engine_empty_query():
    settings = Settings(
        use_chroma_retriever=False,
        use_llm_generator=False,
        critic_always_approve=True
    )
    engine = build_default_engine(settings=settings)
    
    response = engine.answer("   ", debug=True)
    assert response.accepted is False
    assert "empty_query" in response.warnings
    assert response.iteration_count == 0

def test_build_default_engine_valid_query():
    settings = Settings(
        use_chroma_retriever=False,
        use_llm_generator=False,
        critic_always_approve=True
    )
    engine = build_default_engine(settings=settings)
    
    response = engine.answer("What is testing?", debug=True)
    # The default simple pipeline should run and return something
    assert response.iteration_count > 0
    assert response.accepted is True
