from __future__ import annotations

from dotenv import load_dotenv
load_dotenv()

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import spacy
from langchain_core.documents import Document

from engine.config.settings import get_settings
from engine.rag.embeddings import EmbeddingConfig, SentenceTransformerEmbedder
from engine.rag.loader import load_documents
from engine.rag.vector_store import ChromaConfig, ChromaVectorStore


@dataclass(frozen=True)
class RagDocument:
	doc_id: str
	text: str
	metadata: dict[str, Any]


@dataclass(frozen=True)
class RagChunk:
	chunk_id: str
	doc_id: str
	chunk_index: int
	text: str
	metadata: dict[str, Any]


def _stable_doc_id(doc: Document) -> str:
	src = str(doc.metadata.get("path") or doc.metadata.get("source") or "")
	base = src if src else doc.page_content[:200]
	return hashlib.sha1(base.encode("utf-8", "ignore")).hexdigest()[:16]


def _get_nlp(model: str) -> Any:
	"""Load spaCy pipeline.

	If the requested model isn't installed, fall back to a blank English pipeline with
	a sentencizer so chunking still works.
	"""

	try:
		nlp = spacy.load(model, disable=["tagger", "parser", "ner", "lemmatizer"])
		# If we disabled the parser (or the model has no sentence segmenter), ensure
		# sentence boundaries exist for `doc.sents`.
		if not (nlp.has_pipe("parser") or nlp.has_pipe("senter") or nlp.has_pipe("sentencizer")):
			nlp.add_pipe("sentencizer")
		return nlp
	except Exception:
		nlp = spacy.blank("en")
		if "sentencizer" not in nlp.pipe_names:
			nlp.add_pipe("sentencizer")
		return nlp


def chunk_documents_spacy(
	docs: list[Document],
	*,
	chunk_size: int,
	chunk_overlap: int,
	spacy_model: str = "en_core_web_sm",
) -> list[RagChunk]:
	nlp = _get_nlp(spacy_model)
	chunks: list[RagChunk] = []

	for d in docs:
		text = d.page_content.strip()
		if not text:
			continue

		doc_id = _stable_doc_id(d)
		base_meta = dict(d.metadata)
		base_meta["doc_id"] = doc_id

		spacy_doc = nlp(text)
		sentences = [s.text.strip() for s in spacy_doc.sents if s.text.strip()]
		if not sentences:
			sentences = [text]

		current: list[str] = []
		current_len = 0
		idx = 0

		def flush() -> None:
			nonlocal current, current_len, idx
			if not current:
				return
			chunk_text = " ".join(current).strip()
			chunk_id = f"{doc_id}::chunk{idx}"
			meta = dict(base_meta)
			meta.update({"chunk_index": idx})
			chunks.append(
				RagChunk(
					chunk_id=chunk_id,
					doc_id=doc_id,
					chunk_index=idx,
					text=chunk_text,
					metadata=meta,
				)
			)
			idx += 1

			# Overlap by carrying suffix sentences until we reach overlap chars.
			if chunk_overlap <= 0:
				current = []
				current_len = 0
				return
			suffix: list[str] = []
			suffix_len = 0
			for sent in reversed(current):
				sent_len = len(sent) + 1
				if suffix_len + sent_len > chunk_overlap and suffix:
					break
				suffix.insert(0, sent)
				suffix_len += sent_len
			current = suffix
			current_len = len(" ".join(current))

		for sent in sentences:
			sent_len = len(sent) + 1
			if current_len + sent_len <= chunk_size:
				current.append(sent)
				current_len += sent_len
				continue

			flush()
			# sentence might be longer than chunk size; hard-split
			if len(sent) > chunk_size:
				start = 0
				while start < len(sent):
					part = sent[start : start + chunk_size].strip()
					if part:
						chunk_id = f"{doc_id}::chunk{idx}"
						meta = dict(base_meta)
						meta.update({"chunk_index": idx})
						chunks.append(
							RagChunk(
								chunk_id=chunk_id,
								doc_id=doc_id,
								chunk_index=idx,
								text=part,
								metadata=meta,
							)
						)
						idx += 1
					start += chunk_size
				current = []
				current_len = 0
			else:
				current = [sent]
				current_len = len(sent)

		flush()

	return chunks


def _emit_record(
	*,
	log_handle: Any | None,
	stdout: bool,
	record: dict[str, Any],
) -> None:
	line = json.dumps(record, ensure_ascii=True)
	if log_handle is not None:
		log_handle.write(line + "\n")
		log_handle.flush()
	if stdout:
		print(line)


def _truncate_text(text: str, *, limit: int = 120) -> str:
	flat = " ".join(text.split())
	if len(flat) <= limit:
		return flat
	if limit <= 3:
		return flat[:limit]
	return flat[: limit - 3] + "..."


def _format_vector_preview(vec: list[float], *, limit: int) -> str:
	if limit <= 0 or not vec:
		return "[]"
	preview = vec[:limit]
	parts = ", ".join(f"{v:.4f}" for v in preview)
	suffix = ", ..." if len(vec) > limit else ""
	return f"[{parts}{suffix}]"


def _embedding_stats(vec: list[float]) -> dict[str, float | int]:
	if not vec:
		return {"dim": 0, "min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0, "norm": 0.0}
	dim = len(vec)
	mean = sum(vec) / dim
	var = sum((v - mean) ** 2 for v in vec) / dim
	std = math.sqrt(var)
	norm = math.sqrt(sum(v * v for v in vec))
	return {
		"dim": dim,
		"min": float(min(vec)),
		"max": float(max(vec)),
		"mean": float(mean),
		"std": float(std),
		"norm": float(norm),
	}


def run_ingest(
	*,
	docs_dir: str,
	glob: str,
	persist_dir: str,
	collection: str,
	reset: bool,
	spacy_model: str,
	embedding_provider: str,
	embedding_model: str,
	log_file: str | None,
	log_stdout: bool,
	log_stdout_human: bool,
	embed_preview: int,
) -> dict[str, Any]:
	settings = get_settings()

	log_handle = None
	if log_file:
		log_path = Path(log_file)
		log_path.parent.mkdir(parents=True, exist_ok=True)
		log_handle = log_path.open("a", encoding="utf-8")

	_emit_record(
		log_handle=log_handle,
		stdout=log_stdout,
		record={
			"type": "ingest_start",
			"docs_dir": docs_dir,
			"glob": glob,
			"persist_dir": persist_dir,
			"collection": collection,
			"spacy_model": spacy_model,
			"embedding_provider": embedding_provider,
			"embedding_model": embedding_model,
			"chunk_size": settings.chunk_size,
			"chunk_overlap": settings.chunk_overlap,
		},
	)
	if log_stdout_human:
		print(
			"INGEST start "
			f"docs_dir={docs_dir} glob={glob} "
			f"persist_dir={persist_dir} collection={collection} "
			f"spacy_model={spacy_model} provider={embedding_provider} model={embedding_model} "
			f"chunk_size={settings.chunk_size} chunk_overlap={settings.chunk_overlap}"
		)

	try:
		docs = load_documents(docs_dir=docs_dir, glob=glob)
		for d in docs:
			_emit_record(
				log_handle=log_handle,
				stdout=log_stdout,
				record={
					"type": "document",
					"metadata": dict(d.metadata),
					"text": d.page_content,
				},
			)
			if log_stdout_human:
				path = d.metadata.get("path") or d.metadata.get("source") or ""
				preview = _truncate_text(d.page_content, limit=140)
				print(
					f"DOC path={path} chars={len(d.page_content)} "
					f"preview=\"{preview}\""
				)

		chunks = chunk_documents_spacy(
			docs,
			chunk_size=settings.chunk_size,
			chunk_overlap=settings.chunk_overlap,
			spacy_model=spacy_model,
		)
		for c in chunks:
			_emit_record(
				log_handle=log_handle,
				stdout=log_stdout,
				record={
					"type": "chunk",
					"chunk_id": c.chunk_id,
					"doc_id": c.doc_id,
					"chunk_index": c.chunk_index,
					"metadata": dict(c.metadata),
					"text": c.text,
				},
			)
			if log_stdout_human:
				preview = _truncate_text(c.text, limit=140)
				print(
					f"CHUNK id={c.chunk_id} idx={c.chunk_index} chars={len(c.text)} "
					f"preview=\"{preview}\""
				)

		store = ChromaVectorStore(config=ChromaConfig(persist_dir=persist_dir, collection_name=collection))
		if reset:
			store.reset()

		from engine.rag.embeddings import get_embedder
		settings.embedding_provider = embedding_provider
		if embedding_provider == "gemini":
			settings.gemini_embedding_model = embedding_model
		else:
			settings.embedding_model_name = embedding_model
			
		embedder = get_embedder(settings)
		embeddings = embedder.embed_texts([c.text for c in chunks])
		for i, c in enumerate(chunks):
			vec = embeddings[i] if i < len(embeddings) else []
			_emit_record(
				log_handle=log_handle,
				stdout=log_stdout,
				record={
					"type": "embedding",
					"chunk_id": c.chunk_id,
					"vector": vec,
				},
			)
			if log_stdout_human:
				stats = _embedding_stats(vec)
				preview = _format_vector_preview(vec, limit=embed_preview)
				print(
					"EMBED "
					f"chunk_id={c.chunk_id} "
					f"dim={stats['dim']} norm={stats['norm']:.4f} "
					f"mean={stats['mean']:.4f} std={stats['std']:.4f} "
					f"min={stats['min']:.4f} max={stats['max']:.4f} "
					f"preview={preview}"
				)

		store.upsert(
			ids=[c.chunk_id for c in chunks],
			documents=[c.text for c in chunks],
			embeddings=embeddings,
			metadatas=[c.metadata for c in chunks],
		)

		result = {
			"documents": len(docs),
			"chunks": len(chunks),
			"collection": collection,
			"persist_dir": persist_dir,
			"stored_count": store.count(),
		}
		_emit_record(
			log_handle=log_handle,
			stdout=log_stdout,
			record={"type": "ingest_complete", **result},
		)
		if log_stdout_human:
			print(
				"INGEST complete "
				f"documents={result['documents']} "
				f"chunks={result['chunks']} "
				f"stored_count={result['stored_count']}"
			)
		return result
	finally:
		if log_handle is not None:
			log_handle.close()


def main() -> None:
	parser = argparse.ArgumentParser(description="Iteria ingestion: load -> chunk -> embed -> store")
	parser.add_argument("--docs-dir", default="data/docs")
	parser.add_argument("--glob", default="**/*.txt")
	parser.add_argument("--persist-dir", default="data/vector_db")
	parser.add_argument("--collection", default="iteria")
	parser.add_argument("--reset", action="store_true")
	parser.add_argument("--spacy-model", default="en_core_web_sm")
	parser.add_argument(
		"--log-file",
		default="",
		help="Optional JSONL log file for documents, chunks, and embeddings",
	)
	parser.add_argument(
		"--log-stdout",
		action="store_true",
		help="Print JSONL log records to stdout as they are generated",
	)
	parser.add_argument(
		"--log-stdout-human",
		action="store_true",
		help="Print human-readable logs to stdout as they are generated",
	)
	parser.add_argument(
		"--embed-preview",
		type=int,
		default=6,
		help="Number of embedding dimensions to preview in human logs",
	)
	parser.add_argument(
		"--embedding-provider",
		default="gemini",
		choices=["local", "gemini"],
		help="Which embedding provider to use",
	)
	parser.add_argument(
		"--embedding-model",
		default="gemini-embedding-2",
		help="Model ID to use (e.g. gemini-embedding-2 or sentence-transformers/all-MiniLM-L6-v2)",
	)

	args = parser.parse_args()
	result = run_ingest(
		docs_dir=args.docs_dir,
		glob=args.glob,
		persist_dir=args.persist_dir,
		collection=args.collection,
		reset=args.reset,
		spacy_model=args.spacy_model,
		embedding_provider=args.embedding_provider,
		embedding_model=args.embedding_model,
		log_file=args.log_file or None,
		log_stdout=bool(args.log_stdout),
		log_stdout_human=bool(args.log_stdout_human),
		embed_preview=max(0, int(args.embed_preview)),
	)
	print("Ingestion complete:")
	for k, v in result.items():
		print(f"- {k}: {v}")


if __name__ == "__main__":
	main()
