from __future__ import annotations

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI
from fastapi.responses import StreamingResponse

from engine.core.engine import build_default_engine
from engine.models import (
    EngineResponse,
    EvaluateRequest,
    EvaluateResponse,
    GenerateRequest,
    GenerateResponse,
    QueryRequest,
    RetrieveRequest,
    RetrieveResponse,
    RewriteRequest,
    RewriteResponse,
    SimpleQueryResponse,
)

app = FastAPI(title="Iteria API", version="0.1.0")
engine = build_default_engine()


@app.get("/api/v1/iteria/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/v1/iteria/query", response_model=EngineResponse)
def query(req: QueryRequest) -> EngineResponse:
    return engine.answer(
        req.query,
        max_iterations=req.max_iterations,
        top_k=req.top_k,
        debug=req.debug,
    )


@app.post("/api/v1/iteria/retrieve", response_model=RetrieveResponse)
def retrieve(req: RetrieveRequest) -> RetrieveResponse:
    top_k = req.top_k or engine.settings.top_k
    retrieved = engine.retriever.retrieve(req.query, top_k=top_k)
    return RetrieveResponse(retrieved=retrieved)


@app.post("/api/v1/iteria/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest) -> GenerateResponse:
    draft = engine.generator.generate(req.query, contexts=req.contexts)
    return GenerateResponse(draft=draft)


@app.post("/api/v1/iteria/generate_stream")
def generate_stream(req: GenerateRequest) -> StreamingResponse:
    """Stream the answer text token-by-token in real time.

    Returns a plain-text stream of the answer as it is generated.
    Citations and memory are updated server-side after the stream completes.
    """
    def _stream():
        for chunk in engine.generator.generate_stream(req.query, contexts=req.contexts):
            yield chunk

    return StreamingResponse(_stream(), media_type="text/plain")


@app.post("/api/v1/iteria/evaluate", response_model=EvaluateResponse)
def evaluate(req: EvaluateRequest) -> EvaluateResponse:
    critic = engine.critic.evaluate(req.query, draft=req.draft, contexts=req.contexts)
    return EvaluateResponse(critic=critic)


@app.post("/api/v1/iteria/rewrite", response_model=RewriteResponse)
def rewrite(req: RewriteRequest) -> RewriteResponse:
    rewritten = engine.rewriter.rewrite(req.query, critic_feedback=req.feedback, draft=req.draft)
    return RewriteResponse(rewritten_query=rewritten)


@app.post("/api/v1/iteria/simple_query", response_model=SimpleQueryResponse)
def simple_query(req: QueryRequest) -> SimpleQueryResponse:
    full_response = engine.answer(
        req.query,
        max_iterations=req.max_iterations,
        top_k=req.top_k,
        debug=True,  # Ensure trace is returned for timing calculation
    )
    
    total_time = 0
    if full_response.trace:
        for trace in full_response.trace:
            total_time += trace.timings_ms.get("total", 0)
            
    return SimpleQueryResponse(
        answer=full_response.answer,
        iteration_count=full_response.iteration_count,
        total_time_ms=total_time,
        accepted=full_response.accepted,
    )
