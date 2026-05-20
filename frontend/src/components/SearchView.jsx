import { useState, useEffect, useRef } from "react";
import PassageDrawer from "./PassageDrawer";

const API_BASE = import.meta.env.VITE_API_URL || "/api";

const SOURCE_NAMES = [
  ["/gospel/",                      "Gospel of Sri Ramakrishna"],
  ["/vivekananda/complete_works",   "Complete Works of Swami Vivekananda"],
  ["/sriramakrishna_thegreatmaster","Sri Ramakrishna: The Great Master"],
  ["/parables/",                    "Parables of Sri Ramakrishna"],
  ["/vivekananda_biography/",       "Life of Swami Vivekananda"],
  ["/swamieastwest/",               "Swami Vivekananda in East and West"],
  ["/ghm_book/",                    "Gospel of the Holy Mother"],
];

function sourceName(url) {
  for (const [prefix, name] of SOURCE_NAMES) {
    if (url.includes(prefix)) return name;
  }
  return url.replace("https://www.ramakrishnavivekananda.info/", "");
}

const PERSON_META = {
  vivekananda: { icon: "🧘", label: "Vivekananda", color: "text-orange-700" },
  ramakrishna:  { icon: "🪷", label: "Ramakrishna", color: "text-rose-700" },
  sarada:       { icon: "🌸", label: "Ma Sarada",   color: "text-pink-700" },
  general:      { icon: "📖", label: "",             color: "text-stone-500" },
};

const SUGGESTED = [
  "How to control the mind?",
  "What is the nature of God?",
  "How to deal with suffering?",
  "Daily spiritual practice",
  "Ego and self-realization",
  "What is devotion (bhakti)?",
];

function excerpt(text, maxLen = 200) {
  let s = text.trim();
  // Chunks often start mid-sentence (lowercase). Find first proper sentence start.
  if (s.length > 0 && s[0] === s[0].toLowerCase() && s[0] !== '"') {
    const m = s.match(/\.\s+([A-Z"])/);
    if (m && m.index < 250) {
      s = s.slice(m.index + 2);
    } else {
      // Fragment too long to skip — prefix with ellipsis so it reads naturally
      s = "…" + s;
    }
  }
  if (s.length <= maxLen) return s;
  const cut = s.lastIndexOf(" ", maxLen);
  return s.slice(0, cut > 0 ? cut : maxLen) + "…";
}

function SkeletonCard() {
  return (
    <div className="bg-white rounded-2xl border border-stone-200 p-5 animate-pulse">
      <div className="flex items-center gap-2 mb-3">
        <div className="w-4 h-4 bg-stone-100 rounded-full" />
        <div className="h-2.5 bg-stone-100 rounded w-24" />
        <div className="h-2.5 bg-stone-100 rounded w-32" />
      </div>
      <div className="space-y-2">
        <div className="h-3 bg-stone-100 rounded w-full" />
        <div className="h-3 bg-stone-100 rounded w-5/6" />
        <div className="h-3 bg-stone-100 rounded w-4/6" />
      </div>
      <div className="mt-4 h-2.5 bg-stone-100 rounded w-20" />
    </div>
  );
}

export default function SearchView({ activePerson, session, initialQuery, onSearch }) {
  const [query,    setQuery]    = useState("");
  const [results,  setResults]  = useState([]);
  const [loading,  setLoading]  = useState(false);
  const [selected, setSelected] = useState(null);
  const [searched, setSearched] = useState(false);
  // Experimental A/B toggle: which embedding space to search.
  // "local" = on-device BGE model (default); "api" = Voyage API.
  const [embedMode, setEmbedMode] = useState("local");
  const [errorMsg,  setErrorMsg]  = useState("");
  const inputRef = useRef(null);
  const lastQueryRef = useRef("");

  async function runSearch(q, person, { record = true, mode = embedMode } = {}) {
    if (loading) return;
    const trimmed = q.trim();
    if (!trimmed) return;
    setLoading(true);
    setSelected(null);
    setSearched(true);
    setErrorMsg("");
    lastQueryRef.current = trimmed;

    try {
      const resp = await fetch(`${API_BASE}/search`, {
        method: "POST",
        headers: {
          "Content-Type":  "application/json",
          "Authorization": `Bearer ${session.access_token}`,
        },
        body: JSON.stringify({ query: trimmed, person: person || null, mode }),
      });
      const data = await resp.json().catch(() => ({}));
      if (resp.status === 409) {
        // Voyage API mode unavailable — tell the user, don't show empty silence.
        setResults([]);
        setErrorMsg(data.error ||
          "Voyage API search is not available. Switch to Local embeddings.");
        return;
      }
      if (!resp.ok) throw new Error(data.error || `API error ${resp.status}`);
      setResults(data.results || []);
      if (record) onSearch?.(trimmed, person);
    } catch (err) {
      console.error(err);
      setResults([]);
      setErrorMsg("Search failed. Please try again.");
    } finally {
      setLoading(false);
    }
  }

  function handleSubmit(e) {
    e?.preventDefault();
    runSearch(query, activePerson);
  }

  // Re-run search when person filter changes (if we already have results)
  useEffect(() => {
    if (searched && lastQueryRef.current) {
      // Filter change isn't a "new" search — don't add it to history
      runSearch(lastQueryRef.current, activePerson, { record: false });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activePerson]);

  // Sidebar click or "New search" — replays the query without recording it
  useEffect(() => {
    if (!initialQuery) return;
    setQuery(initialQuery.q);
    if (initialQuery.q) {
      runSearch(initialQuery.q, activePerson, { record: false });
    } else {
      setResults([]);
      setSearched(false);
      inputRef.current?.focus();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [initialQuery]);

  function handleModeChange(mode) {
    if (mode === embedMode) return;
    setEmbedMode(mode);
    // Re-run the current query against the newly selected embedding space.
    if (searched && lastQueryRef.current) {
      runSearch(lastQueryRef.current, activePerson, { record: false, mode });
    }
  }

  function pickSuggestion(s) {
    setQuery(s);
    runSearch(s, activePerson);
    inputRef.current?.focus();
  }

  return (
    <div className="flex flex-1 min-h-0 overflow-hidden">

      {/* Left: search bar + cards */}
      <div className="flex flex-col flex-1 min-w-0 overflow-hidden">

        {/* Search bar — sticky */}
        <div className="flex-shrink-0 bg-stone-50 border-b border-stone-200 px-6 py-4">
          <form onSubmit={handleSubmit} className="max-w-2xl mx-auto">
            <div className="flex gap-2">
              <div className="flex-1 flex items-center gap-3 bg-white border border-stone-200 focus-within:border-saffron-500 focus-within:ring-2 focus-within:ring-saffron-500/20 rounded-xl px-4 py-2.5 transition-all shadow-sm">
                <svg className="w-4 h-4 text-stone-400 flex-shrink-0" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <circle cx="11" cy="11" r="8"/><path d="m21 21-4.35-4.35"/>
                </svg>
                <input
                  ref={inputRef}
                  type="text"
                  value={query}
                  onChange={e => setQuery(e.target.value)}
                  placeholder="Search the teachings…"
                  className="flex-1 text-sm text-stone-800 placeholder-stone-400 outline-none bg-transparent"
                  autoFocus
                />
                {query && (
                  <button
                    type="button"
                    onClick={() => { setQuery(""); inputRef.current?.focus(); }}
                    className="text-stone-300 hover:text-stone-500 transition-colors"
                    aria-label="Clear"
                  >
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
                      <path d="M18 6 6 18M6 6l12 12"/>
                    </svg>
                  </button>
                )}
              </div>
              <button
                type="submit"
                disabled={!query.trim() || loading}
                className="px-5 py-2.5 bg-maroon-500 hover:bg-maroon-600 disabled:bg-stone-300 text-white text-sm font-medium rounded-xl transition-all active:scale-95 flex-shrink-0"
              >
                {loading ? "…" : "Search"}
              </button>
            </div>

            {/* Experimental embeddings A/B toggle */}
            <div className="mt-2 flex items-center gap-2">
              <span className="text-[11px] text-stone-400 uppercase tracking-wide">
                Embeddings
              </span>
              <div className="inline-flex rounded-lg border border-stone-200 bg-white p-0.5">
                {[
                  { key: "local", label: "BGE" },
                  { key: "gte",   label: "GTE" },
                  { key: "api",   label: "Voyage" },
                ].map(m => (
                  <button
                    key={m.key}
                    type="button"
                    onClick={() => handleModeChange(m.key)}
                    disabled={loading}
                    className={`px-2.5 py-1 text-[11px] font-medium rounded-md transition-all ${
                      embedMode === m.key
                        ? "bg-maroon-500 text-white"
                        : "text-stone-500 hover:text-maroon-500"
                    }`}
                  >
                    {m.label}
                  </button>
                ))}
              </div>
              <span className="text-[10px] text-stone-300 italic">
                experimental — A/B search quality
              </span>
            </div>
          </form>
        </div>

        {/* Results area */}
        <div className="flex-1 overflow-y-auto scrollbar-thin px-6 py-6">
          <div className="max-w-2xl mx-auto">

            {/* Intro state */}
            {!searched && (
              <div className="text-center pt-10 animate-fade-in">
                <div className="text-4xl mb-4">🪷</div>
                <p className="text-sm font-serif text-stone-500 mb-1">
                  Search across the recorded teachings
                </p>
                <p className="text-xs text-stone-400 mb-8">
                  Sri Ramakrishna · Swami Vivekananda · Sri Sarada Devi
                </p>
                <div className="flex flex-wrap gap-2 justify-center mb-10">
                  {SUGGESTED.map(s => (
                    <button
                      key={s}
                      onClick={() => pickSuggestion(s)}
                      className="px-3.5 py-1.5 text-xs text-stone-600 border border-stone-200 rounded-full hover:border-saffron-400 hover:text-maroon-600 hover:bg-saffron-50 transition-all"
                    >
                      {s}
                    </button>
                  ))}
                </div>

                {/* Sources banner */}
                <div className="max-w-sm mx-auto rounded-xl bg-stone-50 border border-stone-200 px-4 py-3 text-left">
                  <p className="text-xs font-semibold text-stone-500 uppercase tracking-wide mb-2">Sources</p>
                  <ul className="space-y-1.5">
                    {[
                      { label: "The Gospel of Sri Ramakrishna", url: "https://www.ramakrishnavivekananda.info/gospel/gospel.htm" },
                      { label: "Sri Ramakrishna — The Great Master", url: "https://www.ramakrishnavivekananda.info/sriramakrishna_thegreatmaster/srk_tgm_content.htm" },
                      { label: "Parables of Sri Ramakrishna", url: "https://www.ramakrishnavivekananda.info/parables/1.htm" },
                      { label: "Complete Works of Swami Vivekananda", url: "https://www.ramakrishnavivekananda.info/vivekananda/complete_works.htm" },
                      { label: "Swami Vivekananda — His Life and Legacy", url: "https://www.ramakrishnavivekananda.info/vivekananda_biography/vivekananda_biography.htm" },
                      { label: "Swami Vivekananda in the East and West", url: "https://www.ramakrishnavivekananda.info/swamieastwest/ew_sv_contents.html" },
                      { label: "Gospel of the Holy Mother", url: "https://www.ramakrishnavivekananda.info/ghm_book/index.htm" },
                    ].map(r => (
                      <li key={r.url} className="flex items-center gap-2 text-xs text-stone-500">
                        <span className="w-1 h-1 rounded-full bg-saffron-400 flex-shrink-0" />
                        <a href={r.url} target="_blank" rel="noopener"
                           className="hover:text-maroon-500 hover:underline transition-colors">
                          {r.label}
                        </a>
                      </li>
                    ))}
                  </ul>
                </div>
              </div>
            )}

            {/* Skeleton */}
            {loading && (
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
                {[1, 2, 3, 4, 5, 6, 7, 8, 9].map(i => <SkeletonCard key={i} />)}
              </div>
            )}

            {/* Error notice (e.g. Voyage API mode unavailable) */}
            {!loading && errorMsg && (
              <div className="mx-auto max-w-md rounded-xl bg-amber-50 border border-amber-200 px-4 py-3 mb-4">
                <p className="text-xs text-amber-800 leading-relaxed">
                  {errorMsg}
                </p>
              </div>
            )}

            {/* No results */}
            {searched && !loading && !errorMsg && results.length === 0 && (
              <p className="text-center text-sm text-stone-400 pt-16">
                No passages found. Try different words.
              </p>
            )}

            {/* Cards grid */}
            {!loading && results.length > 0 && (
              <div className="animate-fade-in">
                <p className="text-xs text-stone-400 mb-3">
                  {results.length} passages ranked by relevance · click any to read in full
                </p>
                <div className={`grid gap-3 ${selected ? "grid-cols-1" : "grid-cols-1 sm:grid-cols-2 lg:grid-cols-3"}`}>
                  {results.map((r, i) => {
                    const meta       = PERSON_META[r.person] || PERSON_META.general;
                    const isSelected = selected === r;
                    const snippet    = r.snippet || excerpt(r.text);
                    return (
                      <button
                        key={i}
                        onClick={() => setSelected(isSelected ? null : r)}
                        className={`text-left bg-white rounded-2xl border shadow-sm p-5 transition-all duration-150 hover:shadow-md hover:border-saffron-300 group w-full flex flex-col ${
                          isSelected
                            ? "border-saffron-400 ring-2 ring-saffron-400/20"
                            : "border-stone-200"
                        }`}
                      >
                        {/* Person + rank row */}
                        <div className="flex items-center justify-between gap-2 mb-2">
                          <div className="flex items-center gap-1.5">
                            <span className="text-sm flex-shrink-0">{meta.icon}</span>
                            {meta.label && (
                              <span className={`text-[11px] font-semibold uppercase tracking-wide ${meta.color}`}>
                                {meta.label}
                              </span>
                            )}
                          </div>
                          <div className="flex items-center gap-1.5 flex-shrink-0">
                            {r.matches > 1 && (
                              <span
                                title={`${r.matches} passages on this page matched your search`}
                                className="text-[10px] font-semibold text-stone-500 bg-stone-100 border border-stone-200 px-1.5 py-0.5 rounded-full"
                              >
                                {r.matches} passages
                              </span>
                            )}
                            {i === 0 && (
                              <span className="text-[10px] font-semibold text-saffron-600 bg-saffron-50 border border-saffron-200 px-1.5 py-0.5 rounded-full">
                                Top match
                              </span>
                            )}
                          </div>
                        </div>

                        {/* Source title — the card headline */}
                        <p className="text-sm font-medium text-stone-800 leading-snug mb-3">
                          {r.title}
                        </p>

                        {/* Most query-relevant snippet from the passage */}
                        <blockquote className="flex-1 border-l-2 border-saffron-400 bg-saffron-50 pl-3 pr-2 py-2 rounded-r-lg">
                          <p className="text-xs text-stone-700 leading-relaxed font-serif italic">
                            "{snippet}"
                          </p>
                        </blockquote>

                        {/* Footer: breadcrumb link + read more */}
                        <div className="mt-3 flex items-center justify-between gap-2">
                          <a
                            href={r.url}
                            target="_blank"
                            rel="noopener"
                            onClick={e => e.stopPropagation()}
                            className="text-[11px] text-stone-400 hover:text-maroon-500 hover:underline truncate transition-colors"
                          >
                            {sourceName(r.url)}
                            {r.title && r.title !== sourceName(r.url) && (
                              <span className="text-stone-300"> › {r.title}</span>
                            )}
                          </a>
                          <div className={`flex items-center gap-1 text-xs flex-shrink-0 transition-colors ${
                            isSelected ? "text-saffron-600" : "text-stone-400 group-hover:text-maroon-500"
                          }`}>
                            <span>{isSelected ? "Reading" : "Read"}</span>
                            <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
                              <path d="M5 12h14M12 5l7 7-7 7"/>
                            </svg>
                          </div>
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>
            )}

          </div>
        </div>
      </div>

      {/* Right: passage drawer */}
      {selected && (
        <PassageDrawer passage={selected} onClose={() => setSelected(null)} />
      )}
    </div>
  );
}
