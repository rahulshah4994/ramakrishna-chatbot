"""
Step 1: Crawl ramakrishnavivekananda.info and build a local search index.

Run this ONCE to download and index all site content:
    python crawl_and_index.py

This will create two files:
    - chunks.json       (text chunks + metadata)
    - embeddings.npy    (vector embeddings for semantic search)

The crawl respects the site by adding a small delay between requests.
Depending on site size this may take 30–90 minutes. Progress is saved
continuously so you can resume if interrupted.
"""

import os
import json
import time
import pickle
import hashlib
import requests
import numpy as np
from urllib.parse import urljoin, urlparse, urlencode
from bs4 import BeautifulSoup
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "backend", ".env"))

# ─── Configuration ────────────────────────────────────────────────────────────

BASE_URL = "https://www.ramakrishnavivekananda.info"
CRAWL_DELAY = 0.6          # seconds between requests (be polite)
MAX_PAGES   = 5000         # safety cap; set to None for unlimited
CHUNK_SIZE  = 400          # words per chunk
CHUNK_OVERLAP = 60         # word overlap between adjacent chunks
EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"   # 1024-dim, much stronger semantic alignment

# Section entry-point URLs. The crawler seeds from these pages and restricts
# itself to the directory each URL lives in. Set to None to crawl the full site.
CRAWL_SECTIONS: list[str] | None = [
    "https://www.ramakrishnavivekananda.info/sriramakrishna_thegreatmaster/srk_tgm_content.htm",
    "https://www.ramakrishnavivekananda.info/gospel/gospel.htm",
    "https://www.ramakrishnavivekananda.info/parables/1.htm",
    "https://www.ramakrishnavivekananda.info/vivekananda/complete_works.htm",
    "https://www.ramakrishnavivekananda.info/ghm_book/index.htm",
    "https://www.ramakrishnavivekananda.info/vivekananda_biography/vivekananda_biography.htm",
    "https://www.ramakrishnavivekananda.info/swamieastwest/ew_sv_contents.html",
]

OUTPUT_CHUNKS      = "chunks.json"
OUTPUT_EMBEDDINGS  = "embeddings.npy"
CRAWL_CACHE_FILE   = "crawl_cache.json"   # tracks visited URLs for resume

# ─── Tagging ──────────────────────────────────────────────────────────────────

GEMINI_MODEL   = "gemini-2.5-flash"
TAG_BATCH_SIZE = 20   # chunks per Gemini call

# Fixed vocabulary — Gemini must pick only from these tags.
# Keeping it canonical prevents synonym drift and makes BM25 matching reliable.
CANONICAL_TAGS = [
    # Yoga paths
    "raja_yoga", "karma_yoga", "bhakti_yoga", "jnana_yoga",
    # Mind & meditation
    "mind_control", "meditation", "concentration", "pranayama", "samadhi",
    # Core Vedantic concepts
    "brahman", "atman", "maya", "karma", "dharma", "vedanta",
    # Devotion & God
    "devotion", "prayer", "divine_mother", "god_realization",
    "grace", "surrender", "incarnation",
    # Character & inner life
    "renunciation", "detachment", "ego", "desire", "attachment",
    "purity", "discrimination", "self_control",
    # Struggles & emotions
    "suffering", "fear", "anger", "grief", "doubt", "temptation",
    # Practice & daily life
    "spiritual_practice", "daily_life", "service", "work", "discipline",
    # Relationships & society
    "householder", "celibacy", "compassion", "relationships",
    # Teaching & transmission
    "teacher_disciple", "parable", "scripture",
    # Liberation
    "self_realization", "liberation", "spiritual_experience",
]

SKIP_EXTENSIONS = {
    ".pdf", ".xlsx", ".xls", ".doc", ".docx",
    ".jpg", ".jpeg", ".png", ".gif", ".svg",
    ".mp3", ".mp4", ".zip", ".tar", ".gz",
}

# ─── Helpers ──────────────────────────────────────────────────────────────────

def is_same_domain(url: str) -> bool:
    return urlparse(url).netloc == urlparse(BASE_URL).netloc

def should_skip(url: str) -> bool:
    parsed = urlparse(url)
    _, ext = os.path.splitext(parsed.path)
    return ext.lower() in SKIP_EXTENSIONS

def normalize_url(url: str) -> str:
    """Strip fragments so #section links don't re-crawl same page."""
    p = urlparse(url)
    return p._replace(fragment="").geturl()


def tag_person(url: str, title: str) -> str:
    """
    Classify a page as belonging to one of three persons based on URL path and title.
    Returns: 'vivekananda' | 'ramakrishna' | 'sarada' | 'general'

    IMPORTANT: match against the URL *path* only, not the full URL.
    The domain (ramakrishnavivekananda.info) contains "vivekananda" so matching
    against the full URL would tag every page as Vivekananda.
    """
    from urllib.parse import urlparse
    path = urlparse(url).path.lower()
    t    = title.lower()

    # Path-prefix rules — ordered from most specific to least
    ramakrishna_paths = ["/gospel/", "/sriramakrishna_thegreatmaster/", "/parables/"]
    sarada_paths      = ["/ghm_book/", "/sarada/", "/holymother/"]
    vivekananda_paths = ["/vivekananda/", "/vivekananda_biography/", "/swamieastwest/"]

    for prefix in ramakrishna_paths:
        if path.startswith(prefix):
            return "ramakrishna"
    for prefix in sarada_paths:
        if path.startswith(prefix):
            return "sarada"
    for prefix in vivekananda_paths:
        if path.startswith(prefix):
            return "vivekananda"

    # Title-based fallback (for edge cases)
    if any(s in t for s in ["vivekananda", "swami", "raja yoga", "karma yoga"]):
        return "vivekananda"
    if any(s in t for s in ["holy mother", "sarada devi", "saradadevi"]):
        return "sarada"
    if any(s in t for s in ["ramakrishna", "gospel", "paramahamsa"]):
        return "ramakrishna"

    return "general"


def extract_text(soup: BeautifulSoup) -> str:
    """Return clean body text, removing nav/script/style noise."""
    body = soup.body or soup  # restrict to <body> so <title> in <head> is excluded
    # Standard structural tags
    for tag in body(["script", "style", "nav", "footer", "header", "h2", "table"]):
        tag.decompose()
    # Breadcrumb bars: <p class="nav"> / <p class="nav right"> across all sources
    for tag in body.find_all(class_="nav"):
        tag.decompose()
    # Chapter/section number labels: <p class="center">CHAPTER V</p>
    for tag in body.find_all("p", class_="center"):
        tag.decompose()
    return " ".join(body.get_text(separator=" ").split())


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    chunks = []
    step = max(chunk_size - overlap, 1)
    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + chunk_size])
        if len(chunk.split()) >= 30:   # skip tiny fragments
            chunks.append(chunk)
    return chunks


# ─── LLM Tagging ─────────────────────────────────────────────────────────────

def tag_chunks_batch(chunks: list[str], gemini_model) -> list[list[str]]:
    """
    Send a batch of chunks to Gemini and return a list of tag lists.
    Each tag list contains 3-6 tags chosen from CANONICAL_TAGS.
    Falls back to [] for any chunk that can't be parsed.
    """
    tag_list_str = ", ".join(CANONICAL_TAGS)
    passages = "\n\n".join(
        f"[{i+1}] {c[:300]}" for i, c in enumerate(chunks)
    )
    prompt = f"""\
You are tagging passages from the spiritual teachings of Sri Ramakrishna, Swami Vivekananda, and Sri Sarada Devi.

Choose 3-6 tags for each passage from ONLY this list:
{tag_list_str}

Output exactly one line per passage in this format (number: tag1, tag2, tag3):
1: tag1, tag2, tag3
2: tag1, tag2

Passages:
{passages}"""

    try:
        response = gemini_model.generate_content(
            prompt,
            generation_config={"max_output_tokens": 512},
        )
        raw = response.text.strip()
        results: list[list[str]] = [[] for _ in chunks]
        valid = set(CANONICAL_TAGS)
        for line in raw.splitlines():
            line = line.strip()
            if not line or ":" not in line:
                continue
            num_part, _, tags_part = line.partition(":")
            try:
                idx = int(num_part.strip()) - 1
            except ValueError:
                continue
            if 0 <= idx < len(chunks):
                tags = [t.strip() for t in tags_part.split(",")]
                results[idx] = [t for t in tags if t in valid]
        return results
    except Exception as e:
        print(f"  [tagging] batch failed: {e}")
        return [[] for _ in chunks]


def tag_all_chunks(chunks: list[str], metadata: list[dict]) -> None:
    """
    Tag every chunk in-place (sets metadata[i]['tags']).
    Skips chunks that already have tags (for resumability).
    Processes in batches of TAG_BATCH_SIZE with a short delay between calls.
    """
    api_key = os.environ.get("GOOGLE_API_KEY", "")
    if not api_key:
        print("⚠  GOOGLE_API_KEY not set — skipping LLM tagging.")
        return

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(GEMINI_MODEL)

    # Find chunks that still need tagging
    untagged = [i for i, m in enumerate(metadata) if not m.get("tags")]
    if not untagged:
        print("   → All chunks already tagged.")
        return

    print(f"🏷  Tagging {len(untagged):,} chunks in batches of {TAG_BATCH_SIZE}…")
    batches = [untagged[i:i+TAG_BATCH_SIZE] for i in range(0, len(untagged), TAG_BATCH_SIZE)]

    for b_num, batch_idxs in enumerate(tqdm(batches, unit="batch")):
        batch_chunks = [chunks[i] for i in batch_idxs]
        tag_lists = tag_chunks_batch(batch_chunks, model)
        for idx, tags in zip(batch_idxs, tag_lists):
            metadata[idx]["tags"] = tags
        # Brief pause to stay within rate limits
        if b_num < len(batches) - 1:
            time.sleep(0.5)


# ─── Crawl ────────────────────────────────────────────────────────────────────

def crawl() -> list[dict]:
    """
    BFS crawl of the entire site.
    Returns a list of dicts: {url, title, text}
    Saves progress to CRAWL_CACHE_FILE so it can resume.
    """
    # Derive allowed path prefixes from section entry URLs (e.g. "/gospel/")
    allowed_paths = None
    if CRAWL_SECTIONS:
        allowed_paths = list({
            "/" + urlparse(u).path.lstrip("/").split("/")[0] + "/"
            for u in CRAWL_SECTIONS
        })
        print(f"📂 Restricting crawl to: {allowed_paths}")

    # Load cache (for resume)
    if os.path.exists(CRAWL_CACHE_FILE):
        with open(CRAWL_CACHE_FILE) as f:
            cache = json.load(f)
        visited  = set(cache["visited"])
        pages    = cache["pages"]
        to_visit = cache["to_visit"]
        print(f"▶  Resuming crawl — {len(visited)} pages already visited, "
              f"{len(to_visit)} in queue.")
    else:
        visited  = set()
        pages    = []
        # Seed from section entry points so links are discovered immediately;
        # fall back to homepage for a full-site crawl.
        to_visit = list(CRAWL_SECTIONS) if CRAWL_SECTIONS else [BASE_URL + "/"]

    session = requests.Session()
    session.headers.update({"User-Agent": "RamakrishnaBot/1.0 (educational chatbot)"})

    def save_cache():
        with open(CRAWL_CACHE_FILE, "w") as f:
            json.dump({"visited": list(visited), "pages": pages,
                       "to_visit": to_visit}, f)

    try:
        while to_visit:
            if MAX_PAGES and len(pages) >= MAX_PAGES:
                print(f"⚠  Reached MAX_PAGES={MAX_PAGES} limit.")
                break

            url = to_visit.pop(0)
            url = normalize_url(url)

            if url in visited or should_skip(url) or not is_same_domain(url):
                continue

            # Restrict to allowed path prefixes if configured
            if allowed_paths:
                parsed_path = urlparse(url).path
                if not any(parsed_path.startswith(p) for p in allowed_paths):
                    visited.add(url)  # mark visited so we don't re-queue it
                    continue

            visited.add(url)

            try:
                resp = session.get(url, timeout=15)
                content_type = resp.headers.get("Content-Type", "")
                if "text/html" not in content_type:
                    continue

                soup = BeautifulSoup(resp.text, "lxml")
                title = soup.title.string.strip() if soup.title else url
                text  = extract_text(soup)

                if len(text.split()) < 40:   # skip near-empty pages
                    continue

                pages.append({"url": url, "title": title, "text": text})
                print(f"  [{len(pages):>4}] {title[:70]}")

                # Discover links
                for a in soup.find_all("a", href=True):
                    href = urljoin(url, a["href"])
                    href = normalize_url(href)
                    if href not in visited and is_same_domain(href) and not should_skip(href):
                        to_visit.append(href)

                time.sleep(CRAWL_DELAY)

            except Exception as exc:
                print(f"  ✗ {url}  →  {exc}")

            # Save progress every 50 pages
            if len(pages) % 50 == 0:
                save_cache()

    except KeyboardInterrupt:
        print("\n⚠  Interrupted — saving progress...")

    save_cache()
    print(f"\n✅ Crawl complete: {len(pages)} pages collected.")
    return pages


# ─── Index ────────────────────────────────────────────────────────────────────

def build_index(pages: list[dict]):
    """Chunk pages and compute sentence embeddings."""

    print("\n📄 Chunking pages…")
    all_chunks   = []
    all_metadata = []

    for page in pages:
        person = tag_person(page["url"], page["title"])
        chunks = chunk_text(page["text"], CHUNK_SIZE, CHUNK_OVERLAP)
        for chunk in chunks:
            all_chunks.append(chunk)
            all_metadata.append({
                "url":    page["url"],
                "title":  page["title"],
                "person": person,
            })

    print(f"   → {len(all_chunks):,} chunks from {len(pages):,} pages")

    # Tag every chunk with canonical concept labels via Gemini
    tag_all_chunks(all_chunks, all_metadata)

    # Build a page lookup: url → {title, text}
    # Full page text is stored so app.py can serve coherent passages
    # rather than stitching together disconnected chunks.
    page_lookup = {
        p["url"]: {
            "title":  p["title"],
            "text":   p["text"],
            "person": tag_person(p["url"], p["title"]),
        }
        for p in pages
    }

    # Save chunks + metadata + full page texts
    with open(OUTPUT_CHUNKS, "w", encoding="utf-8") as f:
        json.dump(
            {"chunks": all_chunks, "metadata": all_metadata, "pages": page_lookup},
            f,
            ensure_ascii=False,
        )
    print(f"   → Saved {OUTPUT_CHUNKS}")

    print(f"\n🔢 Computing embeddings with '{EMBEDDING_MODEL}'…")
    print("   (First run downloads the model ~80 MB — please wait)")
    model = SentenceTransformer(EMBEDDING_MODEL)

    embeddings = model.encode(
        all_chunks,
        show_progress_bar=True,
        batch_size=64,
        convert_to_numpy=True,
    )

    np.save(OUTPUT_EMBEDDINGS, embeddings)
    print(f"   → Saved {OUTPUT_EMBEDDINGS}  "
          f"(shape: {embeddings.shape})")

    print("\n🎉 Index ready! You can now run:  python app.py")


# ─── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  Ramakrishna–Vivekananda Chatbot — Crawl & Index")
    print("=" * 60)
    print(f"  Site   : {BASE_URL}")
    print(f"  Delay  : {CRAWL_DELAY}s between requests")
    print(f"  Chunks : {CHUNK_SIZE} words, {CHUNK_OVERLAP} word overlap")
    print()

    if os.path.exists(CRAWL_CACHE_FILE):
        with open(CRAWL_CACHE_FILE) as f:
            cache = json.load(f)
        cached_pages = cache.get("pages", [])
        if cached_pages:
            print(f"✅ Found crawl cache with {len(cached_pages):,} pages.")
            ans = input("Re-index from cache (no network requests)? [Y/n] ").strip().lower()
            if ans != "n":
                build_index(cached_pages)
                exit(0)

    if os.path.exists(OUTPUT_CHUNKS) and os.path.exists(OUTPUT_EMBEDDINGS):
        ans = input("Index files already exist. Re-crawl the site? [y/N] ").strip().lower()
        if ans != "y":
            print("Using existing index. Run  python app.py  to start the chatbot.")
            exit(0)

    pages = crawl()

    if not pages:
        print("❌ No pages were crawled. Check your internet connection.")
        exit(1)

    build_index(pages)
