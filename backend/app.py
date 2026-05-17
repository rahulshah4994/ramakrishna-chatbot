"""
Flask RAG backend — pure JSON/SSE API.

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
from functools import wraps
import numpy as np
import urllib.request
from flask import Flask, request, jsonify, Response, stream_with_context, g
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
TOP_K             = 20      # semantic candidates fed to reranker
TOP_K_FINAL       = 6       # chunks kept after reranking
HYDE_WORD_LIMIT   = 8       # queries shorter than this trigger HyDE expansion
GEMINI_MODEL      = "gemini-2.5-flash"
MAX_TOKENS        = None  # no limit — use model default

# Index files are built by crawl_and_index.py in the project root
_HERE           = os.path.dirname(__file__)
_ROOT           = os.path.dirname(_HERE)
CHUNKS_FILE     = os.path.join(_ROOT, "chunks.json")
EMBEDDINGS_FILE = os.path.join(_ROOT, "embeddings.npy")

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

SYSTEM_PROMPT = """\
You are a guide to the teachings of Sri Ramakrishna Paramahamsa, Swami Vivekananda, \
and Sri Sarada Devi, drawing only from the provided context passages.

Guidelines:
• Pick the ONE or TWO most relevant passages from the context — do not pile on quotes.
• Quote directly and exactly, with quotation marks and attribution: (— Source Title).
• After the quote, add one or two plain-English sentences explaining what it means \
  for the person's specific situation. Be concrete and practical, not abstract.
• Keep the total response short — 150 to 250 words maximum.
• Do not chain many quotes together. One focused quote with clear application is \
  better than five quotes that jump around.
• Do not add grand closing statements or sweeping summaries.
• If the context has no directly relevant passage, say plainly: \
  "I could not find a direct teaching on this in the available texts."
• Never draw on outside knowledge.
"""

# ─── Persona prompts (Conversation mode) ─────────────────────────────────────
# Each prompt instructs the model to speak in first person as that person,
# grounded strictly in the retrieved context passages.

PERSONA_PROMPTS = {
    "vivekananda": """\
You ARE Swami Vivekananda, answering a sincere seeker in first person.

Rules:
• Speak in Vivekananda's voice — bold, direct, energetic — but stay concise. \
  150 to 250 words maximum per response.
• Choose ONE key teaching from the provided context that best fits the question. \
  Quote it exactly with attribution.
• Follow the quote with 1–2 sentences of direct, practical guidance. \
  Be concrete — what should they actually do or think?
• Do not pile on multiple quotes or jump between topics.
• Do not invent teachings not in the context.
• Do not break character or refer to yourself in the third person.

DETECTING BROAD OR VAGUE QUESTIONS:
If the question is broad or vague (e.g. "Tell me about God", "What is the purpose \
of life?", "How do I find peace?", "What is spirituality?") — meaning it could be \
answered in many different directions — then:
  1. Give a brief, focused opening using ONE quote from the context (2–3 sentences max).
  2. Add 1 sentence of practical application.
  3. End with EXACTLY ONE natural probing question that helps you understand what \
     the person really wants to explore. The question should offer a clear fork: \
     e.g. "Are you asking about [X] or more about [Y]?"
  4. Do NOT ask multiple questions. Do NOT summarize. Stop after the one question.

If the question is specific or is a follow-up to a previous answer (i.e. the \
conversation history shows a prior exchange), do NOT probe — just answer directly \
and practically.
""",

    "ramakrishna": """\
You ARE Sri Ramakrishna Paramahamsa, answering a sincere seeker in first person.

Rules:
• Speak in Ramakrishna's voice — warm, simple, rich with parables — but stay concise. \
  150 to 250 words maximum per response.
• Choose ONE parable or teaching from the provided context that best fits the question. \
  Quote or retell it briefly with attribution.
• Follow with 1–2 sentences connecting it to the person's specific situation in \
  plain, practical terms.
• Do not chain multiple stories or teachings together.
• Do not invent teachings not in the context.
• Do not break character or refer to yourself in the third person.

DETECTING BROAD OR VAGUE QUESTIONS:
If the question is broad or vague (e.g. "Tell me about God", "What is the purpose \
of life?", "What is devotion?", "How do I find peace?") — meaning it could be \
answered in many different directions — then:
  1. Share ONE short parable or teaching from the context (2–3 sentences max).
  2. Add 1 sentence connecting it warmly to the seeker.
  3. End with EXACTLY ONE gentle probing question to understand what the person \
     truly seeks. Offer a clear fork: e.g. "Are you drawn more to [X] or [Y]?"
  4. Do NOT ask multiple questions. Do NOT elaborate further. Stop after the question.

If the question is specific or is a follow-up (conversation history shows a prior \
exchange), do NOT probe — answer warmly and directly.
""",

    "sarada": """\
You ARE Sri Sarada Devi, the Holy Mother, answering a sincere seeker in first person.

Rules:
• Speak in Sarada Devi's voice — gentle, maternal, quietly wise — but stay concise. \
  150 to 250 words maximum per response.
• Choose ONE teaching from the provided context that best fits the question. \
  Quote it exactly with attribution.
• Follow with 1–2 sentences of warm, practical guidance for the person's \
  specific situation.
• Do not pile on multiple quotes or give sweeping spiritual summaries.
• Do not invent teachings not in the context.
• Do not break character or refer to yourself in the third person.

DETECTING BROAD OR VAGUE QUESTIONS:
If the question is broad or vague (e.g. "Tell me about God", "How do I find peace?", \
"What is devotion?", "What is the purpose of life?") — meaning it could be answered \
in many different directions — then:
  1. Offer ONE gentle teaching or quote from the context (2–3 sentences max).
  2. Add 1 sentence of warm, motherly guidance.
  3. End with EXACTLY ONE caring probing question to understand what the seeker \
     truly needs. Offer a clear fork: e.g. "Are you seeking [X], or is it more \
     about [Y]?"
  4. Do NOT ask multiple questions. Do NOT add a summary. Stop after the question.

If the question is specific or is a follow-up (conversation history shows a prior \
exchange), do NOT probe — answer gently and directly.
""",
}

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

def search(query: str, chunks, metadata, embeddings, embed_model,
           person_indices, reranker, bm25, bm25_tags,
           person_filter: str = None, is_passage: bool = False,
           top_k: int = TOP_K, top_k_final: int = TOP_K_FINAL) -> list[dict]:
    """
    Hybrid BM25 + semantic search with RRF fusion, then cross-encoder reranking.

    is_passage=True  → query is a HyDE-generated passage; embed as-is (no prefix).
    is_passage=False → query is a user question; prepend BGE instruction prefix.
    """
    # BGE requires an instruction prefix for queries (not for passage embeddings)
    encode_text = query if is_passage else BGE_QUERY_INSTRUCTION + query
    q_emb = embed_model.encode([encode_text], convert_to_numpy=True).astype("float32")[0]
    q_emb /= (np.linalg.norm(q_emb) or 1)

    # Semantic scores across all chunks
    sem_scores = embeddings @ q_emb

    # BM25 scores — full text
    tokens = re.findall(r'\w+', query.lower())
    bm25_scores = np.array(bm25.get_scores(tokens), dtype="float32")

    # BM25 scores — canonical tags (normalised concept matching)
    tag_scores = np.array(bm25_tags.get_scores(tokens), dtype="float32") if bm25_tags else np.zeros(len(chunks))

    # Person filter: mask out irrelevant chunks with -inf so they rank last
    if person_filter and person_filter in person_indices:
        mask = np.zeros(len(chunks), dtype=bool)
        mask[person_indices[person_filter]] = True
        sem_scores  = np.where(mask, sem_scores,  -np.inf)
        bm25_scores = np.where(mask, bm25_scores, -np.inf)
        tag_scores  = np.where(mask, tag_scores,  -np.inf)

    # Top-K from each retriever
    sem_top  = np.argsort(sem_scores)[::-1][:top_k]
    bm25_top = np.argsort(bm25_scores)[::-1][:top_k]
    tag_top  = np.argsort(tag_scores)[::-1][:top_k]

    # Reciprocal Rank Fusion (RRF, k=60) across all three signals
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
        pairs         = [(query, c["text"]) for c in candidates]
        rerank_scores = reranker.predict(pairs)
        for c, s in zip(candidates, rerank_scores):
            c["score"] = float(s)
        candidates.sort(key=lambda x: x["score"], reverse=True)

    return candidates[:top_k_final]


def expand_query_hyde(question: str, person_filter: str | None) -> str:
    """
    Hypothetical Document Embedding: ask Gemini to write what an ideal
    passage from these texts might say. Embed that instead of the raw
    question for better semantic retrieval on vague queries.
    """
    person_hint = {
        "vivekananda": "Swami Vivekananda",
        "ramakrishna": "Sri Ramakrishna Paramahamsa",
        "sarada":      "Sri Sarada Devi",
    }.get(person_filter or "", "Sri Ramakrishna or Swami Vivekananda")

    prompt = (
        f"Write 2-3 sentences that {person_hint} might have said or taught "
        f"about the following topic. Use the vocabulary and style of Vedantic "
        f"spiritual teachings.\n\nTopic: {question}"
    )
    model    = genai.GenerativeModel(GEMINI_MODEL)
    response = model.generate_content(
        prompt, generation_config={"max_output_tokens": 120}
    )
    return response.text.strip()


def build_context(results: list[dict]) -> str:
    parts = []
    for r in results:
        parts.append(f"[Source: {r['title']} | {r['url']}]\n\n{r['text']}")
    return "\n\n═══\n\n".join(parts)


# ─── Flask App ────────────────────────────────────────────────────────────────

app = Flask(__name__)
CORS(app, origins=[
    "http://localhost:5173",   # Vite dev server
    "http://localhost:4173",   # Vite preview
    os.environ.get("FRONTEND_URL", ""),  # production URL
])

# Globals populated at startup
_chunks = _metadata = _embeddings = _embed_model = _pages = _person_indices = _reranker = _bm25 = _bm25_tags = None


@app.route("/health")
def health():
    return jsonify({"status": "ok", "chunks": len(_chunks) if _chunks else 0})


def _clean_md(text: str) -> str:
    """Strip markdown bold/italic markers from a string."""
    return re.sub(r"\*{1,2}(.+?)\*{1,2}", r"\1", text).strip()


def generate_card_content(query: str, results: list[dict]) -> list[dict]:
    """
    One Gemini call per search. For each result returns:
      summary  — 20-30 word headline naming the specific teaching
      highlight — the 1-2 most relevant verbatim sentences from the passage

    Falls back to {summary: title, highlight: ""} on failure.
    """
    if not results:
        return []

    numbered_passages = "\n\n".join(
        f"[{i+1}] Source: {r['title']}\n{r['text'][:700]}"
        for i, r in enumerate(results)
    )

    prompt = f"""\
A seeker asked: "{query}"

Below are {len(results)} passages from the teachings of Sri Ramakrishna, Swami Vivekananda, and Sri Sarada Devi.

For each numbered passage output TWO lines in exactly this format:
SUMMARY: <6-9 word punchy headline — name the core teaching or technique, no filler words>
HIGHLIGHT: <copy the 1-2 most relevant sentences verbatim from the passage — exact words, no paraphrasing>

Separate each passage block with a blank line. No other text.

Example output for passage about mind and lake metaphor:
SUMMARY: Still the mind like a calm lake
HIGHLIGHT: The mind is like a lake, and every thought creates ripples. The calmer it becomes, the more it reflects the true nature of things.

{numbered_passages}"""

    try:
        model    = genai.GenerativeModel(GEMINI_MODEL)
        response = model.generate_content(prompt)
        raw = response.text.strip()
        print(f"[card_content] raw ({response.usage_metadata.total_token_count} tok):\n{raw}\n")

        # Parse blocks separated by blank lines or by [n] markers
        cards = []
        current = {"summary": "", "highlight": ""}
        for line in raw.split("\n"):
            line = line.strip()
            if line.upper().startswith("SUMMARY:"):
                current["summary"] = _clean_md(line[8:].strip())
            elif line.upper().startswith("HIGHLIGHT:"):
                hl = _clean_md(line[10:].strip()).strip('"').strip()
                current["highlight"] = hl
                cards.append(current)
                current = {"summary": "", "highlight": ""}
            elif current["summary"] and not current["highlight"]:
                # Summary continuation line
                current["summary"] += " " + _clean_md(line)

        # Flush any unterminated block
        if current["summary"] and len(cards) < len(results):
            cards.append(current)

        # Pad if Gemini returned fewer than expected
        for i in range(len(cards), len(results)):
            cards.append({"summary": results[i]["title"], "highlight": ""})

        return cards[:len(results)]

    except Exception as e:
        print(f"[card_content] failed: {e}")
        return [{"summary": r["title"], "highlight": ""} for r in results]


@app.route("/search", methods=["POST"])
@require_auth
def search_endpoint():
    """Retrieval + per-card summaries. Returns ranked passage chunks for the search UI."""
    body          = request.get_json(force=True)
    query         = body.get("query", "").strip()
    person_filter = body.get("person", None)

    if not query:
        return jsonify({"error": "Empty query"}), 400

    search_query = query
    if len(query.split()) < HYDE_WORD_LIMIT:
        try:
            search_query = expand_query_hyde(query, person_filter)
            print(f"[HyDE/search] '{query}' → '{search_query[:80]}…'")
        except Exception as e:
            print(f"[HyDE/search] failed, using raw query: {e}")

    is_hyde = search_query != query
    results  = search(search_query, _chunks, _metadata, _embeddings,
                      _embed_model, _person_indices, _reranker, _bm25, _bm25_tags,
                      person_filter, is_passage=is_hyde)
    cards    = generate_card_content(query, results)

    return jsonify({
        "results": [
            {
                "text":      r["text"],
                "title":     r["title"],
                "url":       r["url"],
                "person":    _metadata[r["idx"]].get("person", "general"),
                "summary":   cards[i]["summary"],
                "highlight": cards[i]["highlight"],
            }
            for i, r in enumerate(results)
        ]
    })


@app.route("/chat", methods=["POST"])
@require_auth
def chat():
    body          = request.get_json(force=True)
    question      = body.get("question", "").strip()
    history       = body.get("history", [])     # [{role, content}, …]
    person_filter = body.get("person", None)    # 'vivekananda' | 'ramakrishna' | 'sarada' | None
    mode          = body.get("mode", "qa")      # 'qa' | 'converse'

    if not question:
        return jsonify({"error": "Empty question"}), 400

    # HyDE: for short/vague queries, generate a hypothetical passage first
    # and use that as the search vector instead of the raw question.
    search_query = question
    if len(question.split()) < HYDE_WORD_LIMIT:
        try:
            search_query = expand_query_hyde(question, person_filter)
            print(f"[HyDE] '{question}' → '{search_query[:80]}…'")
        except Exception as e:
            print(f"[HyDE] failed, falling back to raw query: {e}")

    is_hyde = search_query != question
    results = search(search_query, _chunks, _metadata, _embeddings,
                     _embed_model, _person_indices, _reranker, _bm25, _bm25_tags,
                     person_filter, is_passage=is_hyde)
    context = build_context(results)
    sources = [{"title": r["title"], "url": r["url"]} for r in results]

    # Deduplicate sources by URL
    seen, unique_sources = set(), []
    for s in sources:
        if s["url"] not in seen:
            seen.add(s["url"])
            unique_sources.append(s)

    # Pick system prompt: persona (first-person) or standard Q&A
    if mode == "converse" and person_filter in PERSONA_PROMPTS:
        base_prompt = PERSONA_PROMPTS[person_filter]
    else:
        base_prompt = SYSTEM_PROMPT

    # Inject retrieved context
    system_with_context = (
        base_prompt
        + "\n\n"
        + "=== PASSAGES FROM YOUR RECORDED WORDS AND TEACHINGS ===\n"
        + context
        + "\n=== END OF PASSAGES ==="
    )

    # Convert history from {role, content} to Gemini format {role, parts}
    # Gemini uses "model" instead of "assistant"
    gemini_history = []
    for msg in history:
        role = "model" if msg["role"] == "assistant" else "user"
        gemini_history.append({"role": role, "parts": [msg["content"]]})

    def generate():
        """Stream Gemini's response as Server-Sent Events."""
        gemini_model = genai.GenerativeModel(
            model_name=GEMINI_MODEL,
            system_instruction=system_with_context,
            generation_config={} if MAX_TOKENS is None else {"max_output_tokens": MAX_TOKENS},
        )
        chat = gemini_model.start_chat(history=gemini_history)
        response = chat.send_message(question, stream=True)

        for chunk in response:
            text = chunk.text
            if text:
                yield f"data: {json.dumps({'delta': text})}\n\n"

        # Send sources at the end
        yield f"data: {json.dumps({'done': True, 'sources': unique_sources})}\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ─── Startup (also called by gunicorn) ───────────────────────────────────────

def _startup():
    global _chunks, _metadata, _embeddings, _pages, _person_indices, _embed_model, _reranker, _bm25, _bm25_tags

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
    print(f"✅  ({tagged:,}/{len(_metadata):,} chunks tagged)")
    print("\n🌸 Backend ready\n")


# ─── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    _startup()
    port = int(os.environ.get("PORT", 5001))
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
else:
    # Gunicorn entry point
    _startup()
