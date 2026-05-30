import os
os.environ["GEMINI_API_KEY"] = "dummy"
os.environ["ITERIA_USE_LLM_GENERATOR"] = "false"
os.environ["ITERIA_CRITIC_ALWAYS_APPROVE"] = "true"

from fastapi.testclient import TestClient
from interfaces.fastapi.app import app


client = TestClient(app)

def test_simple_query_endpoint():
    response = client.post(
        "/api/v1/iteria/simple_query",
        json={"query": "What is Iteria?"}
    )
    assert response.status_code == 200
    data = response.json()
    
    assert "answer" in data
    assert "iteration_count" in data
    assert "total_time_ms" in data
    assert "accepted" in data
    
    assert isinstance(data["iteration_count"], int)
    assert isinstance(data["total_time_ms"], int)
    assert isinstance(data["accepted"], bool)
