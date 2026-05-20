"""
Optional: build a GTE chunk-embedding index for A/B search testing.

Free — this runs the GTE model LOCALLY (no API, no cost). It just takes a
while: ~9k chunks encoded on CPU. RUN THIS ONCE; re-run only to refresh.

What it does:
    Reads chunks.json (built by crawl_and_index.py) and embeds every chunk with
    the local `Alibaba-NLP/gte-large-en-v1.5` model, then writes
    embeddings_gte.npy in the project root — row i corresponds to chunks[i],
    exactly matching the row order of embeddings.npy / embeddings_voyage.npy.

    GTE has an 8192-token context (vs BGE's 512) and is a non-instruction
    model. This produces a SEPARATE embedding space from the BGE embeddings.npy
    and the Voyage file; the backend's "gte" search mode uses this file.

Usage:
    1. Make sure chunks.json exists (run crawl_and_index.py first if not).
    2. From the project root:  python embed_gte.py
    3. The backend picks up embeddings_gte.npy automatically on next startup.

Each chunk is embedded together with its `context` string (if metadata[i]
provides one), matching what crawl_and_index.py and embed_voyage.py do.
"""

import os
import json

import numpy as np
from sentence_transformers import SentenceTransformer

_HERE       = os.path.dirname(os.path.abspath(__file__))
CHUNKS_FILE = os.path.join(_HERE, "chunks.json")
OUTPUT_FILE = os.path.join(_HERE, "embeddings_gte.npy")
GTE_MODEL   = "Alibaba-NLP/gte-large-en-v1.5"


def _chunk_text(chunks: list, metadata: list, i: int) -> str:
    """
    Text to embed for chunk i: prepend the context string when present.

    A `context` field may or may not exist in metadata; using .get() keeps this
    script working either way and matches embed_voyage.py / crawl_and_index.py.
    """
    ctx = metadata[i].get("context", "").strip() if i < len(metadata) else ""
    body = chunks[i]
    return f"{ctx}\n\n{body}" if ctx else body


def main():
    if not os.path.exists(CHUNKS_FILE):
        raise SystemExit(
            "❌  chunks.json not found. Run  python crawl_and_index.py  first."
        )

    with open(CHUNKS_FILE, encoding="utf-8") as f:
        data = json.load(f)
    chunks   = data["chunks"]
    metadata = data["metadata"]
    print(f"📚 Loaded {len(chunks):,} chunks from chunks.json")

    texts = [_chunk_text(chunks, metadata, i) for i in range(len(chunks))]

    print(f"🤖 Loading {GTE_MODEL} (first run downloads the model)…")
    model = SentenceTransformer(GTE_MODEL, trust_remote_code=True)

    print("🔢 Encoding chunks…")
    emb = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype("float32")

    if emb.shape[0] != len(chunks):
        raise SystemExit(
            f"❌  Row count mismatch: {emb.shape[0]} embeddings for "
            f"{len(chunks)} chunks. Aborting without saving."
        )

    np.save(OUTPUT_FILE, emb)
    size_mb = os.path.getsize(OUTPUT_FILE) / 1_048_576
    print(f"✅  Saved {OUTPUT_FILE}")
    print(f"    shape={emb.shape}, dtype={emb.dtype}, size={size_mb:.1f} MB")


if __name__ == "__main__":
    main()
