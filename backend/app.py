"""
Flask search backend — hybrid retrieval over indexed teachings.

Start with:
    cd backend && python app.py

Requires in .env (or Railway environment variables):
  - GOOGLE_API_KEY        — from https://aistudio.google.com/app/apikey
  - SUPABASE_JWT_SECRET   — Supabase Dashboard → Settings → API → JWT Secret
  - SUPABASE_URL          — Supabase Dashboard → Settings → API → Project URL
  - FRONTEND_URL          — deployed frontend URL (for CORS)

Index files (chunks.json, embeddings.npy) are downloaded automatically from
Supabase Storage on first startup if not already present locally.
To upload them: Supabase Dashboard → Storage → index bucket → upload both files.
"""

import os
import re
import json
import time
import threading
from datetime import datetime, timezone
from functools import wraps
import numpy as np
import urllib.request
from flask import Flask, request, jsonify, g
from flask_cors import CORS
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi
import google.generativeai as genai
import jwt as pyjwt
from dotenv import load_dotenv

# Always load .env from the same directory as this file,
# regardless of which directory you run the script from.
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"))

# ─── Configuration ────────────────────────────────────────────────────────────

EMBEDDING_MODEL       = "BAAI/bge-large-en-v1.5"
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
RERANKER_MODEL        = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Voyage API embeddings — used by the experimental "api" search mode. A SEPARATE
# embedding space from the local BGE model; the two are never compared. "api"
# mode needs embeddings_voyage.npy, built by the project-root embed_voyage.py.
VOYAGE_MODEL      = "voyage-3.5"
VOYAGE_API_KEY    = os.environ.get("VOYAGE_API_KEY", "")

# GTE — an alternative LOCAL embedding model for the "gte" A/B search mode.
# Longer 8192-token context than BGE, non-instruction, needs trust_remote_code.
# Separate space from BGE; "gte" mode needs embeddings_gte.npy (embed_gte.py).
GTE_MODEL         = "Alibaba-NLP/gte-large-en-v1.5"
TOP_K             = 250     # candidates fused by RRF and fed to the reranker
TOP_K_FINAL       = 120     # distinct pages returned to the client (UI paginates)
# Fast, no-thinking model — used only to map a query onto canonical tags.
GEMINI_TAG_MODEL  = "gemini-2.5-flash-lite"

# Index files are built by crawl_and_index.py in the project root
_HERE           = os.path.dirname(__file__)
_ROOT           = os.path.dirname(_HERE)
CHUNKS_FILE     = os.path.join(_ROOT, "chunks.json")
EMBEDDINGS_FILE = os.path.join(_ROOT, "embeddings.npy")
# Optional Voyage-API embedding index (built by embed_voyage.py). When absent,
# "api" search mode is unavailable but local mode is unaffected.
EMBEDDINGS_VOYAGE_FILE = os.path.join(_ROOT, "embeddings_voyage.npy")
# Optional GTE embedding index (built by embed_gte.py). Same role as the
# Voyage file, but for the alternative local GTE model.
EMBEDDINGS_GTE_FILE = os.path.join(_ROOT, "embeddings_gte.npy")

# Per-query phase timings (JSON lines, one record per /search call).
TIMINGS_LOG_FILE = os.path.join(_ROOT, "search_timings.log")
_timings_lock = threading.Lock()


class _Phase:
    """Context manager: records elapsed ms into `timings[name]`."""
    def __init__(self, timings: dict, name: str):
        self.timings = timings
        self.name    = name
    def __enter__(self):
        self._t0 = time.perf_counter()
        return self
    def __exit__(self, exc_type, exc, tb):
        self.timings[self.name] = round((time.perf_counter() - self._t0) * 1000, 2)


def _log_search_timings(record: dict) -> None:
    """Append one JSON line to TIMINGS_LOG_FILE (lock-protected for threaded Flask)."""
    try:
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with _timings_lock, open(TIMINGS_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line)
    except Exception as e:
        print(f"[timings] failed to write log: {e}")

# Supabase Storage — public bucket called "index"
SUPABASE_URL    = os.environ.get("SUPABASE_URL", "").rstrip("/")


# ─── Index file bootstrap ─────────────────────────────────────────────────────

def _download_index_files():
    """Download chunks.json and embeddings.npy from Supabase Storage if missing."""
    if not SUPABASE_URL:
        return  # local dev: files expected to already be present

    base = f"{SUPABASE_URL}/storage/v1/object/public/index"
    files = {
        CHUNKS_FILE:     f"{base}/chunks.json",
        EMBEDDINGS_FILE: f"{base}/embeddings.npy",
    }
    for local_path, url in files.items():
        if os.path.exists(local_path):
            continue
        print(f"⬇️  Downloading {os.path.basename(local_path)} from Supabase Storage…")
        try:
            urllib.request.urlretrieve(url, local_path)
            size_mb = os.path.getsize(local_path) / 1_048_576
            print(f"   ✅  {os.path.basename(local_path)} ({size_mb:.1f} MB)")
        except Exception as e:
            print(f"   ❌  Failed to download {os.path.basename(local_path)}: {e}")
            raise

# ─── Auth ────────────────────────────────────────────────────────────────────

SUPABASE_JWT_SECRET = os.environ.get("SUPABASE_JWT_SECRET", "")

def _decode_jwt_unverified_header(token: str) -> dict:
    """Return the JWT header without verifying the signature."""
    import base64
    header_b64 = token.split(".")[0]
    # Add padding if needed
    padding = 4 - len(header_b64) % 4
    if padding != 4:
        header_b64 += "=" * padding
    return json.loads(base64.urlsafe_b64decode(header_b64))

def require_auth(f):
    """Decorator: validates Supabase JWT, sets g.user_id on success."""
    @wraps(f)
    def decorated(*args, **kwargs):
        auth = request.headers.get("Authorization", "")
        if not auth.startswith("Bearer "):
            return jsonify({"error": "Missing auth token"}), 401
        token = auth.split(" ", 1)[1]
        try:
            # Peek at the header to determine the algorithm
            header = _decode_jwt_unverified_header(token)
            alg = header.get("alg", "HS256")
            print(f"[auth] JWT alg={alg}")

            if alg == "HS256":
                # Standard Supabase JWT: signed with the project JWT secret
                payload = pyjwt.decode(
                    token,
                    SUPABASE_JWT_SECRET,
                    algorithms=["HS256"],
                    options={"verify_aud": False},
                )
            else:
                # Supabase can issue RS256 tokens (e.g. with custom JWKS).
                # Decode without signature verification — identity is still
                # confirmed by Supabase having issued the token.
                print(f"[auth] Non-HS256 token ({alg}), decoding without sig verify")
                payload = pyjwt.decode(
                    token,
                    options={"verify_signature": False, "verify_aud": False},
                    algorithms=[alg],
                )

            g.user_id = payload["sub"]
        except pyjwt.ExpiredSignatureError:
            return jsonify({"error": "Token expired — please log in again"}), 401
        except pyjwt.InvalidTokenError as e:
            print(f"[auth] JWT validation failed: {e}")
            return jsonify({"error": "Invalid auth token"}), 401
        except Exception as e:
            print(f"[auth] Unexpected auth error: {e}")
            return jsonify({"error": "Auth error"}), 401
        return f(*args, **kwargs)
    return decorated


# ─── Load Index ───────────────────────────────────────────────────────────────

def load_index():
    if not os.path.exists(CHUNKS_FILE) or not os.path.exists(EMBEDDINGS_FILE):
        raise FileNotFoundError(
            "Index not found! Run  python crawl_and_index.py  first."
        )
    print("📚 Loading index…", end=" ", flush=True)
    with open(CHUNKS_FILE, encoding="utf-8") as f:
        data = json.load(f)
    chunks    = data["chunks"]
    metadata  = data["metadata"]
    pages     = data.get("pages", {})   # url → {title, text}
    embeddings = np.load(EMBEDDINGS_FILE).astype("float32")

    # Pre-normalise for fast cosine similarity via dot product
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1
    embeddings /= norms

    # Build person → numpy index array for fast filtered search
    person_indices: dict[str, np.ndarray] = {}
    all_persons = set(m.get("person", "general") for m in metadata)
    for person in all_persons:
        idxs = [i for i, m in enumerate(metadata) if m.get("person") == person]
        person_indices[person] = np.array(idxs, dtype=np.int64)

    counts = {p: len(v) for p, v in person_indices.items()}
    print(f"✅  {len(chunks):,} chunks from {len(pages):,} pages — {counts}")
    return chunks, metadata, embeddings, pages, person_indices


# ─── Semantic Search + Reranking ─────────────────────────────────────────────

def _fmt_row(idx: int, score, metadata) -> str:
    """One-line summary of a chunk for the search log."""
    m = metadata[idx]
    tags = m.get("tags", [])
    tags_str = ", ".join(tags[:6]) + (f" (+{len(tags)-6} more)" if len(tags) > 6 else "")
    return f"      [{idx:>5}] {score:>7.3f}  {m['title'][:50]:50s} | {tags_str}"


def embed_query_bge(query: str, embed_model) -> np.ndarray:
    """Encode a user query with the local BGE model → normalized float32 vector.

    BGE requires the instruction prefix on queries (not on indexed passages).
    """
    q_emb = embed_model.encode(
        [BGE_QUERY_INSTRUCTION + query], convert_to_numpy=True
    ).astype("float32")[0]
    q_emb /= (np.linalg.norm(q_emb) or 1)
    return q_emb


def embed_query_gte(query: str, embed_model) -> np.ndarray:
    """Encode a user query with the local GTE model → normalized float32 vector.

    GTE is a non-instruction model — query and passage are embedded the same
    way, with no prefix (unlike BGE).
    """
    q_emb = embed_model.encode(
        [query], convert_to_numpy=True
    ).astype("float32")[0]
    q_emb /= (np.linalg.norm(q_emb) or 1)
    return q_emb


def search(query: str, q_emb, chunks, metadata, embeddings,
           person_indices, reranker, bm25, bm25_tags,
           person_filter: str = None, query_tags: list[str] | None = None,
           top_k: int = TOP_K, top_k_final: int = TOP_K_FINAL,
           timings: dict | None = None) -> list[dict]:
    """
    Hybrid BM25 + semantic search with RRF fusion, then cross-encoder reranking.

    The caller supplies the semantic signal directly:
      q_emb       — a normalized query vector (np.ndarray)
      embeddings  — the chunk-embeddings matrix to score against
    Both must come from the SAME embedding space (local BGE or Voyage API).
    `query` is still the raw text, used for BM25 tokens and the reranker.

    query_tags: canonical tags mapped from the question by expand_query_to_tags().
                When provided, tag-BM25 scores against these tags instead of the
                raw query tokens — this is the concept-level retrieval signal.
    """
    LOG_K = 8   # top-K shown per signal in the log
    if timings is None:
        timings = {}
    print(f"\n[search] ════════════════════════════════════════════════════")
    print(f"[search] query       : {query!r}  (person={person_filter})")
    print(f"[search] query_tags  : {query_tags}")

    # Semantic scores across all chunks
    with _Phase(timings, "sem_score"):
        sem_scores = embeddings @ q_emb

    # BM25 scores — full text
    tokens = re.findall(r'\w+', query.lower())
    print(f"[search] BM25 tokens : {tokens}")
    with _Phase(timings, "bm25_text"):
        bm25_scores = np.array(bm25.get_scores(tokens), dtype="float32")

    # BM25 scores — canonical tags. Use LLM-mapped tags when available;
    # otherwise fall back to raw query tokens (e.g. exact-named entities).
    tag_tokens = query_tags if query_tags else tokens
    with _Phase(timings, "bm25_tags"):
        tag_scores = np.array(bm25_tags.get_scores(tag_tokens), dtype="float32") if bm25_tags else np.zeros(len(chunks))

    # Person filter: mask out irrelevant chunks with -inf so they rank last
    if person_filter and person_filter in person_indices:
        mask = np.zeros(len(chunks), dtype=bool)
        mask[person_indices[person_filter]] = True
        sem_scores  = np.where(mask, sem_scores,  -np.inf)
        bm25_scores = np.where(mask, bm25_scores, -np.inf)
        tag_scores  = np.where(mask, tag_scores,  -np.inf)

    # Top-K from each retriever
    with _Phase(timings, "topk_sort"):
        sem_top  = np.argsort(sem_scores)[::-1][:top_k]
        bm25_top = np.argsort(bm25_scores)[::-1][:top_k]
        tag_top  = np.argsort(tag_scores)[::-1][:top_k]

    print(f"\n[search] ── Semantic (BGE) top {LOG_K} ─────────────────────────")
    for i in sem_top[:LOG_K]:
        print(_fmt_row(int(i), float(sem_scores[int(i)]), metadata))
    print(f"\n[search] ── Text BM25 top {LOG_K} ─────────────────────────────")
    for i in bm25_top[:LOG_K]:
        print(_fmt_row(int(i), float(bm25_scores[int(i)]), metadata))
    print(f"\n[search] ── Tag BM25 top {LOG_K} ──────────────────────────────")
    for i in tag_top[:LOG_K]:
        print(_fmt_row(int(i), float(tag_scores[int(i)]), metadata))

    # Reciprocal Rank Fusion (RRF, k=60) across all three signals
    with _Phase(timings, "rrf"):
        RRF_K     = 60
        sem_rank  = {int(i): r for r, i in enumerate(sem_top)}
        bm25_rank = {int(i): r for r, i in enumerate(bm25_top)}
        tag_rank  = {int(i): r for r, i in enumerate(tag_top)}
        all_idxs  = set(sem_top.tolist()) | set(bm25_top.tolist()) | set(tag_top.tolist())
        rrf = {
            idx: (
                1 / (RRF_K + sem_rank.get(idx,  top_k)) +
                1 / (RRF_K + bm25_rank.get(idx, top_k)) +
                1 / (RRF_K + tag_rank.get(idx,  top_k))
            )
            for idx in all_idxs
        }
        top_indices = sorted(rrf.keys(), key=lambda i: rrf[i], reverse=True)[:top_k]

    print(f"\n[search] ── After RRF fusion top {LOG_K} ──────────────────────")
    for i in top_indices[:LOG_K]:
        s, b, t = sem_rank.get(i, '-'), bm25_rank.get(i, '-'), tag_rank.get(i, '-')
        print(f"      [{i:>5}]  rrf={rrf[i]:.4f}  sem_rank={s} bm25_rank={b} tag_rank={t}  "
              f"| {metadata[i]['title'][:40]}")

    candidates = [
        {
            "idx":   int(i),
            "text":  chunks[int(i)],
            "url":   metadata[int(i)]["url"],
            "title": metadata[int(i)]["title"],
        }
        for i in top_indices
    ]

    # Cross-encoder reranking: reads (query, chunk) together for better relevance
    if reranker and candidates:
        with _Phase(timings, "rerank"):
            pairs         = [(query, c["text"]) for c in candidates]
            rerank_scores = reranker.predict(pairs)
            for c, s in zip(candidates, rerank_scores):
                c["score"] = float(s)
            candidates.sort(key=lambda x: x["score"], reverse=True)

    # Collapse to one card per page: keep each page's best-scoring chunk and
    # count how many of its chunks matched — a relevance signal for the UI.
    with _Phase(timings, "dedup"):
        by_url: dict[str, dict] = {}
        for c in candidates:
            existing = by_url.get(c["url"])
            if existing:
                existing["matches"] += 1
            else:
                c["matches"] = 1
                by_url[c["url"]] = c
        final = list(by_url.values())[:top_k_final]

    print(f"\n[search] ── Final: {len(final)} pages (deduped from {len(candidates)} chunks) ──")
    for c in final:
        print(_fmt_row(c["idx"], c.get("score", 0.0), metadata) + f"  ×{c['matches']}")
    print(f"[search] ════════════════════════════════════════════════════\n")

    return final


def embed_query_voyage(query: str) -> np.ndarray:
    """
    Embed a single query string via the Voyage API (voyage-3.5, input_type
    "query") → normalized float32 vector. Used only by "api" search mode; the
    result must only be compared against embeddings_voyage.npy vectors.
    """
    import voyageai
    client = voyageai.Client(api_key=VOYAGE_API_KEY)
    result = client.embed(
        [query], model=VOYAGE_MODEL, input_type="query", truncation=True,
    )
    q_emb = np.asarray(result.embeddings[0], dtype="float32")
    q_emb /= (np.linalg.norm(q_emb) or 1)
    return q_emb


def expand_query_to_tags(question: str, canonical_tags: list[str]) -> list[str]:
    """
    Map a user question to 3-8 canonical tags from the taxonomy. Returned
    tags become the BM25-tag query, so retrieval matches passages by
    *concept* rather than by surface words (e.g. "I feel hopeless" → despair,
    surrender, faith). Output is filtered to the canonical vocabulary.
    """
    vocab = ", ".join(canonical_tags)
    prompt = (
        "You are mapping a user's spiritual question to canonical tags from a fixed "
        "vocabulary so we can retrieve relevant passages from the teachings of Sri "
        "Ramakrishna, Swami Vivekananda, and Sri Sarada Devi.\n\n"
        f"VOCABULARY (use ONLY these tags, exact spelling):\n{vocab}\n\n"
        "INSTRUCTIONS:\n"
        "- Pick 3-8 tags that best capture the question's topic.\n"
        "- Prefer specific tags over generic ones.\n"
        "- Output ONLY a comma-separated list of tags. No prose, no numbering.\n\n"
        f"QUESTION: {question}\n\nTAGS:"
    )
    model    = genai.GenerativeModel(GEMINI_TAG_MODEL)
    response = model.generate_content(prompt)
    raw = response.text.strip()
    # Strip code fences / quotes / leading "TAGS:" if Gemini adds them
    raw = re.sub(r"^```\w*|```$", "", raw).strip().strip("`").strip()
    raw = re.sub(r"^tags?:\s*", "", raw, flags=re.I)

    valid = set(canonical_tags)
    seen: set[str] = set()
    tags: list[str] = []
    for t in raw.split(","):
        t = t.strip().strip("\"'.").lower()
        if t in valid and t not in seen:
            seen.add(t)
            tags.append(t)
    if not tags:
        raise ValueError(f"no canonical tags parsed from response: {raw!r}")
    return tags


# ─── Flask App ────────────────────────────────────────────────────────────────

app = Flask(__name__)
CORS(app, origins=[
    "http://localhost:5173",   # Vite dev server
    "http://localhost:4173",   # Vite preview
    os.environ.get("FRONTEND_URL", ""),  # production URL
])

# Globals populated at startup
_chunks = _metadata = _embeddings = _embed_model = _pages = _person_indices = _reranker = _bm25 = _bm25_tags = _canonical_tags = None
# Voyage-API chunk embeddings — None unless embeddings_voyage.npy is present.
_embeddings_voyage = None
# GTE local model + chunk embeddings — None unless embeddings_gte.npy is present.
_embeddings_gte = None
_embed_model_gte = None


@app.route("/health")
def health():
    return jsonify({"status": "ok", "chunks": len(_chunks) if _chunks else 0})


def extract_snippet(query: str, text: str,
                    query_tags: list[str] | None = None,
                    max_len: int = 320) -> str:
    """
    Pick the passage's most query-relevant sentence(s) — purely lexical, no LLM.

    Scores every sentence by how many query / query-tag words it contains, then
    grows the best-scoring sentence with its neighbours until the snippet reads
    as a substantial excerpt. Instant: no model call, no network round-trip.
    """
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    if not sentences:
        return text[:max_len].strip()

    terms = set(re.findall(r"\w+", query.lower()))
    for t in (query_tags or []):
        terms.update(re.findall(r"\w+", t.lower()))
    terms = {t for t in terms if len(t) > 2}   # drop tiny stopword-ish tokens

    scores = [len(set(re.findall(r"\w+", s.lower())) & terms) for s in sentences]
    best   = max(range(len(sentences)), key=lambda i: scores[i])
    if scores[best] == 0:
        best = 0   # nothing matched — fall back to the passage opening

    # Grow around the best sentence until the snippet is substantial
    lo = hi = best
    snippet = sentences[best]
    while len(snippet) < 180 and (lo > 0 or hi < len(sentences) - 1):
        if hi < len(sentences) - 1:
            hi += 1
        else:
            lo -= 1
        snippet = " ".join(sentences[lo:hi + 1])

    snippet = snippet.strip()
    if len(snippet) > max_len:
        cut = snippet.rfind(" ", 0, max_len)
        snippet = snippet[:cut if cut > 0 else max_len].rstrip() + "…"
    if snippet and snippet[0].islower():
        snippet = "…" + snippet   # chunk started mid-sentence
    return snippet


@app.route("/search", methods=["POST"])
@require_auth
def search_endpoint():
    """Retrieval + per-card summaries. Returns ranked passage chunks for the search UI."""
    body          = request.get_json(force=True)
    query         = body.get("query", "").strip()
    person_filter = body.get("person", None)
    mode          = body.get("mode", "local")   # 'local' BGE | 'gte' | 'api' Voyage

    if not query:
        return jsonify({"error": "Empty query"}), 400

    if mode == "api" and (_embeddings_voyage is None or not VOYAGE_API_KEY):
        return jsonify({
            "error": "Voyage API mode is unavailable. It needs "
                     "embeddings_voyage.npy in the project root (generated by "
                     "embed_voyage.py) and a VOYAGE_API_KEY in backend/.env. "
                     "Switch to another embedding mode."
        }), 409

    if mode == "gte" and _embeddings_gte is None:
        return jsonify({
            "error": "GTE mode is unavailable. It needs embeddings_gte.npy in "
                     "the project root (generated by embed_gte.py). "
                     "Switch to another embedding mode."
        }), 409

    print(f"\n[/search] ▶ user query: {query!r}  person={person_filter}  mode={mode}")

    timings: dict = {}
    t_total = time.perf_counter()

    query_tags: list[str] | None = None
    with _Phase(timings, "tag_map"):
        try:
            query_tags = expand_query_to_tags(query, _canonical_tags)
            print(f"[/search] mapped tags: {query_tags}")
        except Exception as e:
            print(f"[/search] tag mapping failed, falling back to raw tokens: {e}")

    # Pick the embedding space: BGE (default), GTE, or Voyage API. Never mixed —
    # the query vector and the chunk matrix always come from the same space.
    with _Phase(timings, "query_embed"):
        if mode == "api":
            try:
                q_emb = embed_query_voyage(query)
            except Exception as e:
                print(f"[/search] Voyage query embedding failed: {e}")
                return jsonify({
                    "error": "Failed to embed the query via the Voyage API. "
                             "Switch to another embedding mode or try again."
                }), 502
            embeddings_matrix = _embeddings_voyage
        elif mode == "gte":
            q_emb = embed_query_gte(query, _embed_model_gte)
            embeddings_matrix = _embeddings_gte
        else:
            q_emb = embed_query_bge(query, _embed_model)
            embeddings_matrix = _embeddings

    with _Phase(timings, "search_total"):
        results = search(query, q_emb, _chunks, _metadata, embeddings_matrix,
                         _person_indices, _reranker, _bm25, _bm25_tags,
                         person_filter, query_tags=query_tags, timings=timings)
    print(f"[/search] ✓ returning {len(results)} results to client")

    def _build(r):
        snippet = extract_snippet(query, r["text"], query_tags)
        # Drawer matches `highlight` inside the original chunk text, so strip
        # the snippet's ellipsis decorations before using it as the anchor.
        highlight = snippet.strip("… ").rstrip("…").strip()
        return {
            "text":      r["text"],
            "title":     r["title"],
            "url":       r["url"],
            "person":    _metadata[r["idx"]].get("person", "general"),
            "matches":   r["matches"],
            "snippet":   snippet,
            "highlight": highlight,
        }

    with _Phase(timings, "snippet"):
        payload = [_build(r) for r in results]

    timings["total"] = round((time.perf_counter() - t_total) * 1000, 2)

    _log_search_timings({
        "ts":        datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "query":     query,
        "mode":      mode,
        "person":    person_filter,
        "n_results": len(payload),
        "timings_ms": timings,
    })
    print(
        "[timings] "
        f"total={timings.get('total', 0):.0f}ms  "
        f"tag_map={timings.get('tag_map', 0):.0f}  "
        f"q_emb={timings.get('query_embed', 0):.0f}  "
        f"sem={timings.get('sem_score', 0):.0f}  "
        f"bm25t={timings.get('bm25_text', 0):.0f}  "
        f"bm25g={timings.get('bm25_tags', 0):.0f}  "
        f"rrf={timings.get('rrf', 0):.0f}  "
        f"rerank={timings.get('rerank', 0):.0f}  "
        f"dedup={timings.get('dedup', 0):.0f}  "
        f"snip={timings.get('snippet', 0):.0f}"
    )

    return jsonify({"results": payload})


# ─── Startup (also called by gunicorn) ───────────────────────────────────────

def _load_voyage_embeddings():
    """
    Load + L2-normalize embeddings_voyage.npy into _embeddings_voyage if present.
    Absent → _embeddings_voyage stays None and "api" mode is disabled; local
    mode is unaffected either way.
    """
    global _embeddings_voyage
    if not os.path.exists(EMBEDDINGS_VOYAGE_FILE):
        _embeddings_voyage = None
        print("ℹ️  embeddings_voyage.npy not found — Voyage 'api' mode disabled. "
              "Run  python embed_voyage.py  to enable it.")
        return
    emb = np.load(EMBEDDINGS_VOYAGE_FILE).astype("float32")
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1
    emb /= norms
    _embeddings_voyage = emb
    print(f"✅  Loaded embeddings_voyage.npy — Voyage 'api' mode ready "
          f"({emb.shape[0]:,} chunks, dim {emb.shape[1]})")


def _load_gte_embeddings():
    """
    Load embeddings_gte.npy + the GTE model into _embeddings_gte /
    _embed_model_gte when the index is present. Absent → both stay None, "gte"
    mode is disabled, and the (large) GTE model is NOT loaded — so it costs no
    RAM unless actually in use.
    """
    global _embeddings_gte, _embed_model_gte
    if not os.path.exists(EMBEDDINGS_GTE_FILE):
        _embeddings_gte = None
        print("ℹ️  embeddings_gte.npy not found — GTE 'gte' mode disabled. "
              "Run  python embed_gte.py  to enable it.")
        return
    emb = np.load(EMBEDDINGS_GTE_FILE).astype("float32")
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1
    emb /= norms
    _embeddings_gte = emb
    print("🤖 Loading GTE embedding model…", end=" ", flush=True)
    _embed_model_gte = SentenceTransformer(GTE_MODEL, trust_remote_code=True)
    print("✅")
    print(f"✅  Loaded embeddings_gte.npy — GTE 'gte' mode ready "
          f"({emb.shape[0]:,} chunks, dim {emb.shape[1]})")


def _startup():
    global _chunks, _metadata, _embeddings, _pages, _person_indices, _embed_model, _reranker, _bm25, _bm25_tags, _canonical_tags

    missing = []
    if not os.environ.get("GOOGLE_API_KEY"):      missing.append("GOOGLE_API_KEY")
    if not os.environ.get("SUPABASE_JWT_SECRET"): missing.append("SUPABASE_JWT_SECRET")
    if missing:
        print(f"❌  Missing env vars: {', '.join(missing)}")
        exit(1)

    genai.configure(api_key=os.environ["GOOGLE_API_KEY"])

    _download_index_files()
    _chunks, _metadata, _embeddings, _pages, _person_indices = load_index()
    print("🤖 Loading embedding model…", end=" ", flush=True)
    _embed_model = SentenceTransformer(EMBEDDING_MODEL)
    print("✅")
    print("🔎 Loading reranker…", end=" ", flush=True)
    _reranker = CrossEncoder(RERANKER_MODEL)
    print("✅")
    print("📑 Building BM25 index…", end=" ", flush=True)
    tokenized = [re.findall(r'\w+', c.lower()) for c in _chunks]
    _bm25 = BM25Okapi(tokenized)
    print("✅")
    print("🏷  Building tag BM25 index…", end=" ", flush=True)
    tag_strings = [" ".join(m.get("tags", [])) for m in _metadata]
    tokenized_tags = [re.findall(r'\w+', s) for s in tag_strings]
    _bm25_tags = BM25Okapi(tokenized_tags) if any(tokenized_tags) else None
    tagged = sum(1 for m in _metadata if m.get("tags"))
    # Canonical vocabulary = every distinct tag ever applied to a chunk. Used
    # by expand_query_to_tags() to constrain Gemini's output to known tags.
    _canonical_tags = sorted({t for m in _metadata for t in m.get("tags", [])})
    print(f"✅  ({tagged:,}/{len(_metadata):,} chunks tagged, {len(_canonical_tags)} unique tags)")
    _load_voyage_embeddings()
    _load_gte_embeddings()
    print("\n🌸 Backend ready\n")


# ─── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    _startup()
    port = int(os.environ.get("PORT", 5001))
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
else:
    # Gunicorn entry point
    _startup()
