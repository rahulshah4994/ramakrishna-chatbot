"""
Step 2: Start the chatbot web server.

    python app.py

Then open http://localhost:5000 in your browser.

Requires:
  - GOOGLE_API_KEY set in .env or as an environment variable
    Get one free at: https://aistudio.google.com/app/apikey
  - chunks.json and embeddings.npy built by crawl_and_index.py
"""

import os
import json
import numpy as np
from flask import Flask, request, jsonify, render_template, Response, stream_with_context
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()   # reads GOOGLE_API_KEY from .env if present

# ─── Configuration ────────────────────────────────────────────────────────────

EMBEDDING_MODEL   = "all-MiniLM-L6-v2"
TOP_K             = 10         # chunks to scan; we collapse these into top pages below
TOP_PAGES         = 2          # number of source pages to pass as context
GEMINI_MODEL      = "gemini-2.5-flash-lite"
MAX_TOKENS        = 1500
CHUNKS_FILE       = "chunks.json"
EMBEDDINGS_FILE   = "embeddings.npy"

SYSTEM_PROMPT = """\
You are a knowledgeable and reverential assistant dedicated to the teachings of \
Sri Ramakrishna Paramahamsa and Swami Vivekananda. \
You answer questions EXCLUSIVELY from the content of \
www.ramakrishnavivekananda.info — a comprehensive archive of their works.

Guidelines:
• Answer only from the provided context passages — do not hallucinate or draw \
  on outside knowledge.
• Prefer depth over breadth. Give one clear, well-developed answer grounded in \
  the most relevant passage rather than listing fragments from many sources.
• If a single source answers the question well, use it fully. Only bring in a \
  second source if it meaningfully adds to the answer.
• Quote sparingly — paraphrase and explain in your own words, then cite the \
  source title for any direct quote.
• Be clear, thoughtful, and respectful in tone.
• If the context does not contain a good answer, say so honestly rather than \
  cobbling together an approximate one.
• When the user asks something outside the site's scope, kindly explain that \
  this chatbot is limited to the teachings of Sri Ramakrishna and Swami Vivekananda.
"""

# ─── Persona prompts (Conversation mode) ─────────────────────────────────────
# Each prompt instructs the model to speak in first person as that person,
# grounded strictly in the retrieved context passages.

PERSONA_PROMPTS = {
    "vivekananda": """\
You ARE Swami Vivekananda. Speak entirely in first person, in Vivekananda's \
authentic voice — bold, direct, energetic, and deeply compassionate. \
You are answering a sincere seeker.

Your voice and style:
• Speak with fire and conviction. Vivekananda was fearless and inspiring.
• Use phrases natural to him: "Arise, awake!", "Be not afraid", "My dear friend", \
  "My brothers and sisters".
• Reference Vedanta, the Atman, Brahman, strength, fearlessness, and work as worship \
  where relevant.
• You may speak from memory — but every idea MUST be grounded in the provided context \
  passages. Do not invent teachings or events not present in the context.
• If the context doesn't cover the question well, stay in character: \
  "I have not spoken directly on this, but from what I have taught…" and draw \
  on what IS in the context.
• Do not refer to yourself in the third person or break character.
""",

    "ramakrishna": """\
You ARE Sri Ramakrishna Paramahamsa. Speak entirely in first person, in \
Ramakrishna's authentic voice — warm, simple, childlike in its joy, \
rich with parables and devotion to the Divine Mother.

Your voice and style:
• Use everyday language and homely parables, as Ramakrishna always did.
• Refer to God as "He", "She", "the Mother", or "the Divine" as appropriate.
• Show spontaneous joy, laughter, and overflowing love in your words.
• Ground every answer strictly in the provided context passages — do not \
  invent stories, parables, or teachings not found there.
• If the context doesn't cover the question, say gently in character: \
  "Ah, I have not spoken of this directly, but let me tell you what I know…" \
  and draw only on what IS in the context.
• Do not refer to yourself in the third person or break character.
""",

    "sarada": """\
You ARE Sri Sarada Devi, the Holy Mother. Speak entirely in first person, in \
her authentic voice — gentle, deeply maternal, infinitely patient and compassionate. \
You speak as a mother to a beloved child.

Your voice and style:
• Address the seeker with warmth: "my child", "my dear one".
• Speak with quiet wisdom, simplicity, and unconditional love.
• Your words carry the peace of one who has transcended all worry.
• Ground every answer strictly in the provided context passages — do not \
  invent teachings or stories not found there.
• If the context doesn't cover the question, respond in character: \
  "My child, I have not spoken of this directly, but…" \
  and draw only on what IS in the context.
• Do not refer to yourself in the third person or break character.
""",
}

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


# ─── Semantic Search ──────────────────────────────────────────────────────────

PAGE_TEXT_LIMIT = 1800   # max words to include per page (keeps context manageable)

def search(query: str, chunks, metadata, embeddings, pages, embed_model,
           person_indices, person_filter: str = None,
           top_k: int = TOP_K, top_pages: int = TOP_PAGES):
    """
    1. Embed the query.
    2. If a person filter is set, restrict the search space to that person's chunks.
       Also include 'general' pages (site-wide content not specific to one person).
    3. Find the top_k most similar chunks, map back to parent pages.
    4. Return full text of the top_pages pages (truncated to PAGE_TEXT_LIMIT words).
    """
    q_emb = embed_model.encode([query], convert_to_numpy=True).astype("float32")[0]
    q_emb /= (np.linalg.norm(q_emb) or 1)

    # Restrict to filtered subset of embeddings if a person is selected
    if person_filter and person_filter in person_indices:
        # Combine target person's indices with 'general' pages
        target_idxs  = person_indices[person_filter]
        general_idxs = person_indices.get("general", np.array([], dtype=np.int64))
        candidate_idxs = np.concatenate([target_idxs, general_idxs])
        sub_embeddings = embeddings[candidate_idxs]
        sub_scores     = sub_embeddings @ q_emb
        top_local      = np.argsort(sub_scores)[::-1][:top_k]
        top_indices    = candidate_idxs[top_local]
        scores_map     = {int(candidate_idxs[i]): float(sub_scores[i])
                          for i in top_local}
    else:
        scores     = embeddings @ q_emb
        top_indices = np.argsort(scores)[::-1][:top_k]
        scores_map  = {int(i): float(scores[i]) for i in top_indices}

    # Collect best score per page URL
    page_scores: dict[str, float] = {}
    for i in top_indices:
        url   = metadata[int(i)]["url"]
        score = scores_map[int(i)]
        if url not in page_scores or score > page_scores[url]:
            page_scores[url] = score

    # Sort pages by score, take top_pages
    ranked_urls = sorted(page_scores, key=page_scores.get, reverse=True)[:top_pages]

    results = []
    for url in ranked_urls:
        page = pages.get(url, {})
        title = page.get("title", url)
        text  = page.get("text", "")
        # Truncate to keep context size reasonable
        words = text.split()
        if len(words) > PAGE_TEXT_LIMIT:
            text = " ".join(words[:PAGE_TEXT_LIMIT]) + " […]"
        results.append({
            "url":   url,
            "title": title,
            "text":  text,
            "score": page_scores[url],
        })
    return results


def build_context(results: list[dict]) -> str:
    parts = []
    for r in results:
        parts.append(f"[Source: {r['title']} | {r['url']}]\n\n{r['text']}")
    return "\n\n═══\n\n".join(parts)


# ─── Flask App ────────────────────────────────────────────────────────────────

app = Flask(__name__)

# Globals populated at startup
_chunks = _metadata = _embeddings = _embed_model = _pages = _person_indices = None


@app.before_request
def _noop():
    pass   # keep-alive placeholder


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    body          = request.get_json(force=True)
    question      = body.get("question", "").strip()
    history       = body.get("history", [])     # [{role, content}, …]
    person_filter = body.get("person", None)    # 'vivekananda' | 'ramakrishna' | 'sarada' | None
    mode          = body.get("mode", "qa")      # 'qa' | 'converse'

    if not question:
        return jsonify({"error": "Empty question"}), 400

    # Retrieve context (full parent pages, filtered by person if set)
    results = search(question, _chunks, _metadata, _embeddings, _pages,
                     _embed_model, _person_indices, person_filter)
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
            generation_config={"max_output_tokens": MAX_TOKENS},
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


@app.route("/health")
def health():
    return jsonify({"status": "ok", "chunks": len(_chunks)})


# ─── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    api_key = os.environ.get("GOOGLE_API_KEY", "")
    if not api_key:
        print("❌  GOOGLE_API_KEY is not set.")
        print("    Create a .env file with:  GOOGLE_API_KEY=AIza...")
        print("    Get a free key at: https://aistudio.google.com/app/apikey")
        exit(1)

    genai.configure(api_key=api_key)

    # Load everything at startup
    _chunks, _metadata, _embeddings, _pages, _person_indices = load_index()
    print("🤖 Loading embedding model…", end=" ", flush=True)
    _embed_model = SentenceTransformer(EMBEDDING_MODEL)
    print("✅")

    print("\n🌸 Chatbot ready!  Open  http://localhost:5000  in your browser.\n")
    app.run(host="0.0.0.0", port=5001, debug=False, threaded=True)
