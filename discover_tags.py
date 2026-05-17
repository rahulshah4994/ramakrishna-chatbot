"""
Discover gaps in the canonical tag taxonomy by sampling chunks and asking
Gemini to propose tags WITHOUT vocabulary constraints.

Usage:
    python discover_tags.py [--sample N]

Output:
    discovered_tags.json — { "proposed_tag": frequency, ... } sorted by frequency

Workflow:
  1. Run this script (takes ~5-10 minutes for 200 chunks)
  2. Open discovered_tags.json
  3. Look for high-frequency tags that aren't in TAG_FACETS in crawl_and_index.py
  4. Add the missing ones to the appropriate facet
  5. Run crawl_and_index.py to tag the full corpus
"""

import os
import json
import time
import random
import argparse
from collections import Counter
from urllib.parse import urlparse

import google.generativeai as genai
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv(os.path.join(os.path.dirname(__file__), "backend", ".env"))

CHUNKS_FILE   = os.path.join(os.path.dirname(__file__), "chunks.json")
OUTPUT_FILE   = os.path.join(os.path.dirname(__file__), "discovered_tags.json")
GEMINI_MODEL  = "gemini-2.5-flash"
BATCH_SIZE    = 10


def stratified_sample(chunks: list[str], metadata: list[dict], n: int) -> list[int]:
    """Sample n chunk indices stratified by URL path prefix (source book)."""
    by_source: dict[str, list[int]] = {}
    for i, m in enumerate(metadata):
        path = urlparse(m["url"]).path
        prefix = "/" + path.split("/")[1] + "/" if "/" in path[1:] else path
        by_source.setdefault(prefix, []).append(i)

    print(f"📚 Sources found: {list(by_source.keys())}")
    per_source = max(1, n // len(by_source))
    sampled: list[int] = []
    for src, idxs in by_source.items():
        chosen = random.sample(idxs, min(per_source, len(idxs)))
        sampled.extend(chosen)
        print(f"   {src:45s}  → sampled {len(chosen)} of {len(idxs)}")
    return sampled[:n]


def propose_tags_batch(chunks: list[str], model) -> list[list[str]]:
    """Ask Gemini for free-form concept tags (no taxonomy)."""
    passages = "\n\n".join(f"[{i+1}] {c[:400]}" for i, c in enumerate(chunks))
    prompt = f"""\
You are analyzing passages from the spiritual teachings of Sri Ramakrishna, \
Swami Vivekananda, and Sri Sarada Devi.

For each passage below, propose 6-10 concept tags that capture what the passage \
is ABOUT. Tags should be:
- lowercase snake_case (e.g. "fear_of_death", "japa_meditation", "guru_disciple")
- specific concepts (NOT generic words like "spirituality" or "religion")
- usable as search labels (e.g. "anger_at_god" not "discussion")
- mixture of: Vedantic terms, practices, emotions, life situations, \
  characters, places, teaching methods

OUTPUT FORMAT (one line per passage):
1: tag1, tag2, tag3, tag4, tag5, tag6
2: tag1, tag2, tag3, tag4, tag5
...

PASSAGES:
{passages}"""

    try:
        resp = model.generate_content(
            prompt,
            generation_config={"max_output_tokens": 2048},
        )
        results: list[list[str]] = [[] for _ in chunks]
        for line in resp.text.strip().splitlines():
            if ":" not in line:
                continue
            num_part, _, tags_part = line.partition(":")
            try:
                idx = int(num_part.strip()) - 1
            except ValueError:
                continue
            if 0 <= idx < len(chunks):
                tags = [t.strip().lower().replace(" ", "_") for t in tags_part.split(",")]
                results[idx] = [t for t in tags if t and t.replace("_", "").isalpha()]
        return results
    except Exception as e:
        print(f"  [discover] batch failed: {e}")
        return [[] for _ in chunks]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=200,
                        help="Number of chunks to sample (default: 200)")
    args = parser.parse_args()

    api_key = os.environ.get("GOOGLE_API_KEY", "")
    if not api_key:
        print("❌ GOOGLE_API_KEY not set in backend/.env")
        return
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(GEMINI_MODEL)

    print(f"📖 Loading chunks from {CHUNKS_FILE}…")
    with open(CHUNKS_FILE) as f:
        data = json.load(f)
    chunks   = data["chunks"]
    metadata = data["metadata"]
    print(f"   → {len(chunks):,} chunks total")

    random.seed(42)
    sample_idxs = stratified_sample(chunks, metadata, args.sample)
    print(f"\n🎯 Sampled {len(sample_idxs)} chunks for discovery\n")

    # Try to load existing partial results to resume
    counter: Counter[str] = Counter()
    processed_idxs: set[int] = set()
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE) as f:
            existing = json.load(f)
        counter.update(existing.get("counts", {}))
        processed_idxs = set(existing.get("processed_idxs", []))
        print(f"▶  Resuming — {len(processed_idxs)} chunks already processed\n")

    todo = [i for i in sample_idxs if i not in processed_idxs]
    batches = [todo[i:i+BATCH_SIZE] for i in range(0, len(todo), BATCH_SIZE)]

    for batch_idxs in tqdm(batches, unit="batch"):
        batch_chunks = [chunks[i] for i in batch_idxs]
        proposed = propose_tags_batch(batch_chunks, model)
        for idx, tags in zip(batch_idxs, proposed):
            counter.update(tags)
            processed_idxs.add(idx)

        # Persist incrementally
        with open(OUTPUT_FILE, "w") as f:
            json.dump({
                "sample_size":    len(processed_idxs),
                "unique_tags":    len(counter),
                "counts":         dict(counter.most_common()),
                "processed_idxs": sorted(processed_idxs),
            }, f, indent=2)
        time.sleep(0.5)

    print(f"\n✅ Discovery complete.")
    print(f"   Sampled chunks:  {len(processed_idxs)}")
    print(f"   Unique tags:     {len(counter)}")
    print(f"   → Written to {OUTPUT_FILE}")
    print(f"\n📋 Top 50 discovered tags:")
    for tag, n in counter.most_common(50):
        print(f"   {n:4d}  {tag}")


if __name__ == "__main__":
    main()
