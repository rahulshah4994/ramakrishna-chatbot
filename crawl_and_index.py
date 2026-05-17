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
import re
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

GEMINI_MODEL   = "gemini-2.5-flash-lite"
TAG_BATCH_SIZE = 10   # chunks per Gemini call

# Faceted canonical vocabulary. Gemini picks 1-3 tags from EACH relevant facet
# (skipping facets that don't apply). The facet structure produces richer,
# more balanced tag sets than a flat list and helps the model reason by category.
# All tags are lowercase snake_case so BM25 tokenization gives exact matches.
TAG_FACETS: dict[str, list[str]] = {
    "Vedantic concepts": [
        "brahman", "atman", "maya", "karma", "dharma", "samsara", "moksha",
        "jiva", "prakriti", "purusha", "ishvara", "advaita", "dvaita",
        "sat_chit_ananda", "turiya", "ahamkara", "buddhi", "manas", "chitta",
        "sushumna", "kundalini", "chakras", "ojas", "prana", "nadis",
        "gunas", "sattva", "rajas", "tamas", "lila", "vasanas", "samskaras",
        # Discovered additions
        "non_duality", "nirguna_brahman", "saguna_brahman", "bhava",
        "bhavamukha", "neti_neti", "subtle_body", "three_gunas", "avidya",
        "omnipresence", "i_consciousness", "ultimate_reality",
        "cause_and_effect", "shakti", "monism",
    ],
    "Yoga paths and practices": [
        "raja_yoga", "karma_yoga", "bhakti_yoga", "jnana_yoga", "hatha_yoga",
        "tantra", "meditation", "japa", "kirtan", "dhyana", "dharana",
        "pratyahara", "pranayama", "asana", "samadhi", "self_inquiry",
        "scriptural_study", "satsang", "pilgrimage", "fasting", "vows",
        "ritual_worship", "image_worship", "mantra_repetition", "silence_mauna",
        "seva_service", "sadhana", "regulation_of_food", "night_vigil",
        # Discovered additions
        "kundalini_yoga", "austerity_tapasya", "solitude", "bhajan",
        "chanting", "dancing", "puja_worship", "selfless_service",
        "social_service", "service_to_guru", "asceticism",
    ],
    "Mind and meditation": [
        "mind_control", "concentration", "distraction", "mental_purification",
        "self_observation", "witness_consciousness", "discrimination_viveka",
        "dispassion_vairagya", "equanimity", "thought_waves", "mental_chatter",
        "subconscious_impressions", "will_power", "intuition",
        "dream_state", "deep_sleep", "waking_state", "stilling_the_mind",
        # Discovered additions
        "mental_discipline", "sense_control", "self_mastery", "introspection",
    ],
    "Devotion and love of God": [
        "devotion_bhakti", "love_of_god", "longing_for_god", "prayer",
        "surrender", "faith", "divine_grace", "viraha_separation",
        "prema_pure_love", "ecstatic_devotion", "chosen_ideal_ishta",
        "god_with_form", "god_without_form", "personal_god", "impersonal_god",
        "incarnation_avatar", "divine_play", "calling_upon_god",
        "love_as_mother", "love_as_child", "love_as_friend", "love_as_beloved",
        # Discovered additions
        "divine_love", "divine_will", "divine_intoxication", "divine_immanence",
        "divine_presence", "divine_power", "divine_providence",
        "madhura_bhava", "child_like_devotion", "self_surrender",
        "trust_in_god",
    ],
    "Deities and spiritual figures": [
        "divine_mother", "kali", "durga", "shiva", "vishnu", "krishna",
        "rama", "hanuman", "ganesha", "saraswati", "lakshmi", "narayana",
        "christ", "buddha", "mohammed", "sufi_saints", "sankara",
        "chaitanya", "ramanuja", "narada", "prahlada", "hindu_pantheon",
        # Discovered additions
        "gopis", "radha", "gauranga", "sankaracharya", "sukadeva", "rishis",
    ],
    "Virtues and character": [
        "purity", "truthfulness", "non_violence", "brahmacharya", "celibacy",
        "contentment", "humility", "patience", "forgiveness", "gratitude",
        "compassion", "charity", "simplicity", "courage", "sincerity",
        "fearlessness", "self_reliance", "perseverance", "faith_in_self",
        "modesty", "integrity", "fortitude",
        # Discovered additions
        "selflessness", "inner_strength", "self_sacrifice", "obedience",
        "simple_living", "inner_purity", "determination",
    ],
    "Vices and obstacles": [
        "lust_kama", "greed_lobha", "anger_krodha", "pride_ahankara",
        "jealousy", "vanity", "hypocrisy", "laziness", "selfishness",
        "attachment_to_world", "attachment_to_body", "attachment_to_money",
        "attachment_to_relations", "worldliness", "materialism",
        "intellectual_pride", "spiritual_pride", "fault_finding",
        "gossip_slander", "backsliding", "restlessness_of_mind",
        # Discovered additions
        "spiritual_bondage", "spiritual_obstacles", "delusion",
        "spiritual_ignorance", "sin", "skepticism", "fanaticism",
        "kama_kanchana_woman_and_gold",
    ],
    "Emotions and inner states": [
        "fear", "doubt", "despair", "depression", "loneliness", "grief",
        "longing", "joy", "ecstasy", "peace", "bliss", "spiritual_dryness",
        "dark_night", "temptation", "struggle", "divine_madness",
        "intoxication_with_god", "weeping_for_god", "anxiety",
        # Discovered additions
        "humor", "playfulness", "inner_peace", "spiritual_ecstasy",
        "spiritual_longing", "spiritual_yearning", "sorrow",
        "spiritual_joy", "spiritual_absorption",
    ],
    "Life and worldly context": [
        "householder_life", "monastic_life", "family_responsibilities",
        "profession_work", "money_wealth", "poverty", "success", "failure",
        "education", "food_and_eating", "sleep", "recreation", "travel",
        "modern_life", "rural_life", "urban_life", "india",
        "foreign_lands", "west_vs_east", "politics_and_society",
        "daily_routine",
        # Discovered additions
        "village_life", "hospitality", "social_reform", "social_upliftment",
        "social_customs", "caste_system_critique", "national_identity",
        "western_audience", "missionary_work", "fundraising",
        "practical_spirituality", "early_life_childhood", "youth",
        "physical_health", "physical_suffering",
    ],
    "Relationships": [
        "marriage", "parenting", "children", "parents", "siblings",
        "friendship", "enemies", "society", "community", "guru_disciple",
        "brotherhood", "women_in_spiritual_life", "men_in_spiritual_life",
        "treatment_of_women", "treatment_of_poor", "treatment_of_oppressed",
        "caste_and_class",
        # Discovered additions
        "householder_devotee", "women_devotees", "devotee_gathering",
        "first_meeting_with_master",
    ],
    "Death and impermanence": [
        "death", "dying_well", "fear_of_death", "after_death",
        "reincarnation", "liberation_at_death", "impermanence",
        "body_consciousness", "illness", "old_age", "mourning",
        # Discovered additions
        "ramakrishna_illness", "past_lives_rebirth",
    ],
    "Teaching forms": [
        "parable", "simile_metaphor", "story_anecdote", "dialogue",
        "dialogue_with_disciple", "question_answer", "exhortation",
        "warning", "encouragement", "correction", "instruction",
        "lecture_sermon", "hymn_song_poem", "letter",
        "conversation", "biographical_episode", "vision_recounted",
        "miracle_recounted",
        # Discovered additions
        "analogy", "storytelling", "philosophical_discussion",
        "lecture_address", "blessing", "inspiration", "personal_correspondence",
        "spiritual_guidance", "spiritual_instruction", "teaching_by_example",
    ],
    "Spiritual experience": [
        "samadhi_experience", "vision_of_god", "audition_inner_sound",
        "divine_touch", "kundalini_awakening", "cosmic_consciousness",
        "god_consciousness", "ego_dissolution", "oneness_advaita_experience",
        "transcendence", "ineffable_experience", "ananda_experience",
        "awakening_moment", "illumination", "light_experiences",
        "spontaneous_realization",
        # Discovered additions
        "mystical_experience", "higher_consciousness", "spiritual_awakening",
        "spiritual_states", "spiritual_visions", "absorption_in_god",
        "bhava_samadhi_state", "direct_experience",
    ],
    "Scripture and texts": [
        "vedas", "upanishads", "bhagavad_gita", "brahma_sutras",
        "yoga_sutras", "puranas", "ramayana", "mahabharata",
        "devi_mahatmya", "narada_bhakti_sutras", "vivekachudamani",
        "new_testament_bible", "quran", "buddhist_texts",
        "futility_of_mere_reading",
        # Discovered additions
        "bhagavata_purana", "shastras_scriptures", "scriptural_authority",
        "scriptural_interpretation",
    ],
    "Ramakrishna-Vivekananda lineage": [
        "sri_ramakrishna", "swami_vivekananda", "sri_sarada_devi",
        "holy_mother", "totapuri", "bhairavi_brahmani", "mathur_babu",
        "keshab_sen", "narendra_naren", "rakhal_brahmananda", "baburam",
        "latu", "hriday", "girish_ghosh", "nag_mahashay", "brahmo_samaj",
        "western_disciples", "sister_nivedita", "miss_macleod",
        "tantric_sadhana_of_master",
        # Discovered additions — RK's family & early life
        "gadadhar_rk_childhood", "kshudiram_father", "chandramani_mother",
        "ramkumar_brother", "rani_rasmani",
        # Discovered additions — Disciples (monastic & lay)
        "swami_brahmananda", "swami_saradananda", "swami_yogananda",
        "swami_ramakrishnananda", "swami_akhandananda", "hazra",
        "rakhal_baburam_latu_hriday_swamis", "bhavanath", "nityagopal",
        "niranjan", "adhar", "harish", "ramlal", "balaram_bose",
        # Discovered additions — Householder devotees & visitors
        "pundit_shashadhar", "vijay_goswami", "mahimacharan",
        "dr_mahendralal_sarkar", "vidyasagar", "captain_viswanath",
        # Discovered additions — Western disciples & supporters
        "sister_christine", "josephine_macleod", "mary_hale", "mrs_ole_bull",
        # Discovered additions — Chronicler
        "m_mahendranath_gupta_recorder",
    ],
    "Places and institutions": [
        "dakshineswar", "jayrambati", "kamarpukur", "belur_math",
        "kali_temple", "varanasi", "vrindavan", "himalayas", "ganges",
        "calcutta", "chicago", "parliament_of_religions",
        "ramakrishna_mission", "ashram_monastery",
        # Discovered additions — India
        "panchavati", "shyampukur", "cossipore", "madras",
        "kashmir", "almora", "darjeeling", "bengali_region",
        # Discovered additions — West (Vivekananda's travels)
        "new_york", "london", "boston", "san_francisco",
        "america", "europe", "england", "ridgely_manor",
    ],
    "Realization and liberation": [
        "self_realization", "god_realization", "liberation_moksha",
        "jivanmukta_free_while_alive", "videha_mukti",
        "nirvikalpa_samadhi", "savikalpa_samadhi", "bhava_samadhi",
        "sahaja_natural_state", "knowledge_of_brahman",
        "direct_perception_of_god",
        # Discovered additions
        "spiritual_freedom", "spiritual_transformation", "spiritual_growth",
        "self_knowledge", "seeing_god_in_all", "unity_of_existence",
    ],
    "Religious traditions and comparison": [
        # New facet — comparative religion themes
        "hinduism", "christianity", "buddhism", "islam", "judaism",
        "vaishnavism", "shaivism", "shaktism", "sufism",
        "brahmo_samaj_movement", "advaita_school", "dvaita_school",
        "vishishtadvaita_school", "universal_religion",
        "interfaith_dialogue", "religious_pluralism", "religious_harmony",
        "religious_tolerance", "religious_dogma", "sectarianism",
        "comparative_religion", "unity_of_religions",
    ],
}

# Flat list derived from facets — used by the search backend for tag-BM25 matching
CANONICAL_TAGS: list[str] = [tag for tags in TAG_FACETS.values() for tag in tags]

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
    Each chunk gets 5-12 tags chosen from CANONICAL_TAGS across multiple facets.
    Falls back to [] for any chunk that can't be parsed.
    """
    facets_str = "\n".join(
        f"  {facet}: {', '.join(tags)}"
        for facet, tags in TAG_FACETS.items()
    )
    passages = "\n\n".join(
        f"[{i+1}] {c[:400]}" for i, c in enumerate(chunks)
    )
    prompt = f"""\
You are tagging passages from the spiritual teachings of Sri Ramakrishna, \
Swami Vivekananda, and Sri Sarada Devi using a fixed faceted taxonomy.

TAXONOMY (organized by facet):
{facets_str}

INSTRUCTIONS:
- For each passage, pick 1-3 tags from EACH facet that is RELEVANT.
- Skip facets that don't apply — do not force tags.
- Total tags per passage: 5-12.
- Use ONLY tags shown above. Do not invent new tags or alter spelling.
- Match tags by their exact lowercase snake_case form.

OUTPUT FORMAT (one line per passage, comma-separated tags):
1: tag1, tag2, tag3, tag4, tag5
2: tag1, tag2, tag3
...

PASSAGES:
{passages}"""

    try:
        # No max_output_tokens — gemini-2.5-flash is a thinking model and a
        # cap eats into its reasoning budget, truncating actual output.
        response = gemini_model.generate_content(prompt)
        raw = response.text.strip()
        results: list[list[str]] = [[] for _ in chunks]
        valid = set(CANONICAL_TAGS)
        MAX_TAGS = 20  # cap to defend against generation loops (model spamming one token)
        # Accept either "1:" or "[1]" prefix (different Gemini variants use different formats)
        prefix_re = re.compile(r'^\s*(?:\[(\d+)\]|(\d+):)\s*(.*)$')
        for line in raw.splitlines():
            m = prefix_re.match(line)
            if not m:
                continue
            num_str = m.group(1) or m.group(2)
            tags_part = m.group(3)
            try:
                idx = int(num_str) - 1
            except ValueError:
                continue
            if 0 <= idx < len(chunks):
                # Dedupe (preserve order), filter by canonical vocab, cap length
                seen: set[str] = set()
                cleaned: list[str] = []
                for t in tags_part.split(","):
                    t = t.strip().lower()
                    if t in valid and t not in seen:
                        seen.add(t)
                        cleaned.append(t)
                        if len(cleaned) >= MAX_TAGS:
                            break
                results[idx] = cleaned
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
