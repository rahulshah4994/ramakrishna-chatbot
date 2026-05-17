function trimFragment(text) {
  const s = text.trim();
  if (s.length > 0 && s[0] === s[0].toLowerCase() && s[0] !== '"') {
    const m = s.match(/\.\s+([A-Z"])/);
    if (m && m.index < 250) return s.slice(m.index + 2);
    return "…" + s;
  }
  return s;
}

// Search for highlight in the ORIGINAL (un-trimmed) text so trimFragment
// doesn't accidentally remove the very sentence we want to mark.
function splitOnHighlight(originalText, highlight) {
  if (!highlight || highlight.length < 10) return null;
  const probe    = highlight.slice(0, 40).toLowerCase();
  const textLow  = originalText.toLowerCase();
  const start    = textLow.indexOf(probe);
  if (start === -1) return null;
  const tail     = highlight.slice(-20).toLowerCase();
  const tailIdx  = textLow.indexOf(tail, start);
  const end      = tailIdx !== -1 ? tailIdx + tail.length : start + highlight.length;
  return [
    originalText.slice(0, start),
    originalText.slice(start, end),
    originalText.slice(end),
  ];
}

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
  vivekananda: { icon: "🧘", label: "Swami Vivekananda" },
  ramakrishna:  { icon: "🪷", label: "Sri Ramakrishna" },
  sarada:       { icon: "🌸", label: "Sri Sarada Devi" },
  general:      { icon: "📖", label: "Teachings" },
};

export default function PassageDrawer({ passage, onClose }) {
  const meta  = PERSON_META[passage.person] || PERSON_META.general;
  // Search in original text before any trimming
  const parts = splitOnHighlight(passage.text, passage.highlight);

  return (
    <div className="flex flex-col w-[45%] min-w-[300px] max-w-[520px] border-l border-stone-200 bg-white flex-shrink-0 animate-slide-in">

      {/* Header */}
      <div className="flex items-start justify-between gap-3 px-5 py-4 border-b border-stone-100 flex-shrink-0">
        <div className="min-w-0">
          <div className="flex items-center gap-1.5 mb-1">
            <span className="text-sm">{meta.icon}</span>
            <span className="text-[11px] font-semibold text-stone-400 uppercase tracking-widest">
              {meta.label}
            </span>
          </div>
          <p className="text-xs text-stone-500 mb-1">
            <a
              href={passage.url}
              target="_blank"
              rel="noopener noreferrer"
              className="hover:text-maroon-500 hover:underline transition-colors"
            >
              {sourceName(passage.url)}
              {passage.title && passage.title !== sourceName(passage.url) && (
                <span className="text-stone-300"> › {passage.title}</span>
              )}
            </a>
          </p>
        </div>
        <button
          onClick={onClose}
          className="flex-shrink-0 w-7 h-7 flex items-center justify-center rounded-lg text-stone-400 hover:text-stone-600 hover:bg-stone-100 transition-all mt-0.5"
          aria-label="Close"
        >
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
            <path d="M18 6 6 18M6 6l12 12"/>
          </svg>
        </button>
      </div>

      {/* Body */}
      <div className="flex-1 overflow-y-auto px-5 py-5 scrollbar-thin">
        {parts ? (
          <p className="text-sm text-stone-700 leading-[1.85] font-serif whitespace-pre-wrap">
            <span className="text-stone-400">{trimFragment(parts[0])}</span>
            <mark className="bg-saffron-100 text-stone-900 rounded px-0.5 not-italic font-normal">
              {parts[1]}
            </mark>
            <span className="text-stone-500">{parts[2]}</span>
          </p>
        ) : (
          <p className="text-sm text-stone-700 leading-[1.85] font-serif whitespace-pre-wrap">
            {trimFragment(passage.text)}
          </p>
        )}
      </div>

      {/* Footer */}
      <div className="px-5 py-4 border-t border-stone-100 flex-shrink-0">
        <a
          href={passage.url}
          target="_blank"
          rel="noopener noreferrer"
          className="inline-flex items-center gap-2 text-xs text-maroon-500 hover:text-maroon-600 transition-all hover:underline"
        >
          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/>
            <polyline points="15 3 21 3 21 9"/>
            <line x1="10" y1="14" x2="21" y2="3"/>
          </svg>
          Read in {sourceName(passage.url)}
        </a>
      </div>
    </div>
  );
}
