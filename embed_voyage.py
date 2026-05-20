"""
Optional: build a Voyage-API chunk-embedding index for A/B search testing.

⚠️  COSTS MONEY — this calls the paid Voyage AI embeddings API and consumes
    Voyage API tokens. The corpus is ~9k chunks, so a single full run embeds
    roughly that many documents. RUN THIS ONCE. Re-running re-embeds everything
    and bills you again. It is NOT part of the normal crawl/index pipeline.

What it does:
    Reads chunks.json (built by crawl_and_index.py) and embeds every chunk with
    the Voyage `voyage-3.5` model, then writes embeddings_voyage.npy in the
    project root — row i corresponds to chunks[i], exactly matching the row
    order of the local embeddings.npy.

    This produces a SEPARATE embedding space from the local BGE embeddings.npy.
    The backend's "api" search mode uses this file; never compare Voyage vectors
    against BGE vectors.

Usage:
    1. Put VOYAGE_API_KEY in backend/.env  (https://dashboard.voyageai.com/)
    2. Make sure chunks.json exists (run crawl_and_index.py first if not).
    3. From the project root:  python embed_voyage.py
    4. The backend picks up embeddings_voyage.npy automatically on next startup.

Each chunk is embedded together with its `context` string (if metadata[i]
provides one) so the Voyage vector captures the surrounding context, matching
whatever the indexing pipeline did for that chunk.
"""

import os
import json
import time

import numpy as np
from tqdm import tqdm
from dotenv import load_dotenv

# Load .env the same way the backend does: the API key lives in backend/.env.
_HERE = os.path.dirname(os.path.abspath(__file__))
load_dotenv(dotenv_path=os.path.join(_HERE, "backend", ".env"))

CHUNKS_FILE      = os.path.join(_HERE, "chunks.json")
OUTPUT_FILE      = os.path.join(_HERE, "embeddings_voyage.npy")
VOYAGE_MODEL     = "voyage-3.5"

# Voyage API limits for voyage-3.5:
#   - at most 1000 texts per request (SDK practical limit ~128)
#   - at most 320K total tokens per request
# We batch conservatively and split a batch further if the token estimate
# would blow the per-request token cap.
MAX_BATCH_TEXTS  = 128
MAX_BATCH_TOKENS = 300_000     # leave headroom under the 320K hard cap
MAX_RETRIES      = 5


def _chunk_text(chunks: list, metadata: list, i: int) -> str:
    """
    Text to embed for chunk i: prepend the context string when present.

    A separate indexing change may add a `context` field to metadata; using
    .get() keeps this script working whether or not that field exists.
    """
    ctx = metadata[i].get("context", "").strip() if i < len(metadata) else ""
    body = chunks[i]
    return f"{ctx}\n\n{body}" if ctx else body


def _embed_with_retry(client, texts: list[str]) -> list[list[float]]:
    """Call Voyage embed() with light exponential backoff on rate-limit errors."""
    for attempt in range(MAX_RETRIES):
        try:
            result = client.embed(
                texts,
                model=VOYAGE_MODEL,
                input_type="document",
                truncation=True,
            )
            return result.embeddings
        except Exception as exc:
            msg = str(exc).lower()
            is_rate_limit = "429" in msg or "rate limit" in msg or "too many" in msg
            if attempt == MAX_RETRIES - 1 or not is_rate_limit:
                raise
            wait = 2 ** attempt
            print(f"  ⚠️  rate-limited ({exc}); retrying in {wait}s "
                  f"(attempt {attempt + 1}/{MAX_RETRIES})")
            time.sleep(wait)
    raise RuntimeError("unreachable")


def _build_batches(client, texts: list[str]) -> list[tuple[int, int]]:
    """
    Yield (start, end) index ranges respecting both the text-count cap and the
    per-request token cap. Token counts come from the Voyage tokenizer.
    """
    batches = []
    start = 0
    n = len(texts)
    while start < n:
        end = min(start + MAX_BATCH_TEXTS, n)
        # Shrink the batch until its token estimate fits the per-request cap.
        while end > start + 1:
            try:
                tok = client.count_tokens(texts[start:end])
            except Exception:
                # If counting fails, fall back to the text-count cap only.
                tok = 0
            if tok <= MAX_BATCH_TOKENS:
                break
            end = start + max(1, (end - start) // 2)
        batches.append((start, end))
        start = end
    return batches


def main():
    api_key = os.environ.get("VOYAGE_API_KEY")
    if not api_key:
        raise SystemExit(
            "❌  VOYAGE_API_KEY not set. Add it to backend/.env "
            "(get a key at https://dashboard.voyageai.com/)."
        )

    if not os.path.exists(CHUNKS_FILE):
        raise SystemExit(
            "❌  chunks.json not found. Run  python crawl_and_index.py  first."
        )

    import voyageai

    with open(CHUNKS_FILE, encoding="utf-8") as f:
        data = json.load(f)
    chunks   = data["chunks"]
    metadata = data["metadata"]
    print(f"📚 Loaded {len(chunks):,} chunks from chunks.json")

    texts = [_chunk_text(chunks, metadata, i) for i in range(len(chunks))]

    client = voyageai.Client(api_key=api_key)

    print("🧮 Planning batches (respecting 128-text / 320K-token caps)…")
    batches = _build_batches(client, texts)
    print(f"   → {len(batches)} request(s)")

    embeddings: list[list[float]] = []
    for start, end in tqdm(batches, desc="Embedding via Voyage", unit="batch"):
        embeddings.extend(_embed_with_retry(client, texts[start:end]))

    arr = np.asarray(embeddings, dtype="float32")
    if arr.shape[0] != len(chunks):
        raise SystemExit(
            f"❌  Row count mismatch: got {arr.shape[0]} embeddings for "
            f"{len(chunks)} chunks. Aborting without saving."
        )

    np.save(OUTPUT_FILE, arr)
    size_mb = os.path.getsize(OUTPUT_FILE) / 1_048_576
    print(f"✅  Saved {OUTPUT_FILE}")
    print(f"    shape={arr.shape}, dtype={arr.dtype}, size={size_mb:.1f} MB")

    # Rough cost / size estimate.
    try:
        total_tokens = client.count_tokens(texts)
    except Exception:
        # Fallback estimate: ~1.3 tokens per word.
        total_tokens = int(sum(len(t.split()) for t in texts) * 1.3)
    print(f"💸 Embedded ~{total_tokens:,} tokens with {VOYAGE_MODEL}. "
          f"Check current pricing at https://docs.voyageai.com/docs/pricing "
          f"to estimate the bill (this run cost Voyage API tokens).")


if __name__ == "__main__":
    main()
