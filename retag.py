"""
Re-tag chunks.json in-place using the current TAG_FACETS taxonomy.

Skips chunks that already have tags (resumable). Saves progress every 10 batches
so an interrupted run can be resumed without losing work.

Usage:
    python3 retag.py
"""

import os
import json
import time

from crawl_and_index import (
    OUTPUT_CHUNKS,
    TAG_BATCH_SIZE,
    GEMINI_MODEL,
    tag_chunks_batch,
)
import google.generativeai as genai
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv(os.path.join(os.path.dirname(__file__), "backend", ".env"))

SAVE_EVERY = 10   # batches between checkpoints


def main():
    api_key = os.environ.get("GOOGLE_API_KEY", "")
    if not api_key:
        print("❌ GOOGLE_API_KEY missing in backend/.env")
        return
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(GEMINI_MODEL)

    print(f"📖 Loading {OUTPUT_CHUNKS}…")
    with open(OUTPUT_CHUNKS) as f:
        data = json.load(f)
    chunks   = data["chunks"]
    metadata = data["metadata"]

    untagged = [i for i, m in enumerate(metadata) if not m.get("tags")]
    print(f"   → {len(chunks):,} total, {len(untagged):,} untagged")

    if not untagged:
        print("✅ Everything already tagged.")
        return

    batches = [untagged[i:i+TAG_BATCH_SIZE] for i in range(0, len(untagged), TAG_BATCH_SIZE)]
    print(f"🏷  Tagging {len(untagged):,} chunks in {len(batches):,} batches of {TAG_BATCH_SIZE}…\n")

    for b_num, batch_idxs in enumerate(tqdm(batches, unit="batch")):
        batch_chunks = [chunks[i] for i in batch_idxs]
        tag_lists = tag_chunks_batch(batch_chunks, model)
        for idx, tags in zip(batch_idxs, tag_lists):
            metadata[idx]["tags"] = tags

        if (b_num + 1) % SAVE_EVERY == 0 or b_num == len(batches) - 1:
            with open(OUTPUT_CHUNKS, "w") as f:
                json.dump(data, f, ensure_ascii=False)

        if b_num < len(batches) - 1:
            time.sleep(0.5)

    tagged_now = sum(1 for m in metadata if m.get("tags"))
    print(f"\n✅ Done. {tagged_now:,}/{len(chunks):,} chunks tagged.")


if __name__ == "__main__":
    main()
