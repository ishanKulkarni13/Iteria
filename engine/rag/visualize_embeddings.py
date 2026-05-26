from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
	records: list[dict[str, Any]] = []
	with path.open("r", encoding="utf-8") as handle:
		for line in handle:
			line = line.strip()
			if not line:
				continue
			try:
				record = json.loads(line)
			except json.JSONDecodeError:
				continue
			if isinstance(record, dict):
				records.append(record)
	return records


def _label_for_chunk(chunk: dict[str, Any], *, color_by: str) -> str:
	if color_by == "doc_id":
		return str(chunk.get("doc_id") or "unknown")
	metadata = chunk.get("metadata") or {}
	if color_by == "filename":
		value = metadata.get("filename") or ""
		if not value:
			path = metadata.get("path") or metadata.get("source") or ""
			value = Path(path).name if path else "unknown"
		return str(value)
	if color_by == "source":
		value = metadata.get("path") or metadata.get("source") or "unknown"
		return str(value)
	return "all"


def _downsample(items: list[tuple[str, list[float], str]], max_points: int) -> list[tuple[str, list[float], str]]:
	if max_points <= 0 or len(items) <= max_points:
		return items
	step = max(1, len(items) // max_points)
	return items[::step][:max_points]


def _pca_2d(matrix: np.ndarray) -> np.ndarray:
	# PCA via SVD: project centered data onto first two principal components.
	centered = matrix - matrix.mean(axis=0, keepdims=True)
	_, _, vt = np.linalg.svd(centered, full_matrices=False)
	components = vt[:2].T
	return centered @ components


def main() -> None:
	parser = argparse.ArgumentParser(description="Visualize embeddings with PCA")
	parser.add_argument("--log-file", default="data/logs/ingest.jsonl")
	parser.add_argument("--out", default="", help="Optional output image path (png)")
	parser.add_argument("--color-by", choices=["filename", "doc_id", "source", "none"], default="filename")
	parser.add_argument("--max-points", type=int, default=500)
	parser.add_argument("--title", default="Embeddings PCA")
	parser.add_argument("--no-show", action="store_true", help="Do not open a plot window")
	args = parser.parse_args()

	log_path = Path(args.log_file)
	if not log_path.exists():
		raise SystemExit(f"Log file not found: {log_path}")

	records = _read_jsonl(log_path)
	chunks_by_id: dict[str, dict[str, Any]] = {}
	embeddings_by_id: dict[str, list[float]] = {}

	for record in records:
		if record.get("type") == "chunk":
			chunk_id = str(record.get("chunk_id") or "")
			if chunk_id:
				chunks_by_id[chunk_id] = record
		elif record.get("type") == "embedding":
			chunk_id = str(record.get("chunk_id") or "")
			vector = record.get("vector")
			if chunk_id and isinstance(vector, list) and vector:
				embeddings_by_id[chunk_id] = vector

	items: list[tuple[str, list[float], str]] = []
	for chunk_id, vector in embeddings_by_id.items():
		chunk = chunks_by_id.get(chunk_id, {})
		label = _label_for_chunk(chunk, color_by=args.color_by)
		items.append((chunk_id, vector, label))

	items.sort(key=lambda x: (x[2], x[0]))
	items = _downsample(items, args.max_points)
	if len(items) < 2:
		raise SystemExit("Not enough embeddings to plot.")

	matrix = np.array([v for _, v, _ in items], dtype=float)
	points = _pca_2d(matrix)
	labels = [label for _, _, label in items]

	fig, ax = plt.subplots(figsize=(8, 6))
	if args.color_by == "none":
		ax.scatter(points[:, 0], points[:, 1], s=18, alpha=0.85)
	else:
		unique = sorted(set(labels))
		cmap = plt.get_cmap("tab20")
		for idx, label in enumerate(unique):
			indices = [i for i, value in enumerate(labels) if value == label]
			color = cmap(idx % 20)
			ax.scatter(points[indices, 0], points[indices, 1], s=18, alpha=0.85, label=label, color=color)
		if len(unique) <= 20:
			ax.legend(loc="best", fontsize=8, frameon=False)

	ax.set_title(args.title)
	ax.set_xlabel("PC1")
	ax.set_ylabel("PC2")
	ax.grid(True, alpha=0.2)
	fig.tight_layout()

	if args.out:
		out_path = Path(args.out)
		out_path.parent.mkdir(parents=True, exist_ok=True)
		fig.savefig(out_path, dpi=160)
		print(f"Saved plot to {out_path}")

	if not args.no_show:
		plt.show()


if __name__ == "__main__":
	main()
