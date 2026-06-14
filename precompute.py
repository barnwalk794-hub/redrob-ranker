"""
Pre-computation script — run this ONCE before rank.py.
This can take as long as needed — only rank.py must complete in <5 minutes.

Usage:
    python precompute.py --candidates ./candidates.jsonl.gz --out ./candidate_embeddings.npy
"""

import gzip
import json
import argparse
import numpy as np
from sentence_transformers import SentenceTransformer


def build_profile_text(c: dict) -> str:
    parts = []
    p = c.get("profile", {})
    parts.append(p.get("headline", ""))
    parts.append(p.get("summary", ""))
    for job in c.get("career_history", []):
        parts.append(job.get("title", ""))
        parts.append(job.get("description", ""))
    for skill in c.get("skills", []):
        parts.append(skill.get("name", ""))
    for edu in c.get("education", []):
        parts.append(edu.get("field_of_study", ""))
    return " ".join(filter(None, parts))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--out", default="candidate_embeddings.npy")
    args = parser.parse_args()

    print("Loading candidates...")
    if args.candidates.endswith(".gz"):
        with gzip.open(args.candidates, "rt") as f:
            candidates = [json.loads(line) for line in f if line.strip()]
    else:
        with open(args.candidates) as f:
            candidates = [json.loads(line) for line in f if line.strip()]
    print(f"Loaded {len(candidates)} candidates.")

    print("Loading model...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    print("Building profile texts...")
    texts = [build_profile_text(c) for c in candidates]

    print("Computing embeddings (this will take several minutes)...")
    embeddings = model.encode(texts, batch_size=256, show_progress_bar=True)

    ids = [c["candidate_id"] for c in candidates]
    np.save(args.out, {"embeddings": embeddings, "ids": ids})
    print(f"Saved embeddings for {len(ids)} candidates to {args.out}")


if __name__ == "__main__":
    main()