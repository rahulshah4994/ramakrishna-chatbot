const FILTERS = [
  { key: "",             icon: "🌐", label: "All" },
  { key: "vivekananda",  icon: "🧘", label: "Vivekananda" },
  { key: "ramakrishna",  icon: "🪷", label: "Ramakrishna" },
  { key: "sarada",       icon: "🌸", label: "Ma Sarada" },
];

const MODES = [
  { key: "qa",       label: "Search" },
  { key: "converse", label: "Converse" },
];

function SidebarToggle({ sidebarOpen, onToggle }) {
  if (sidebarOpen) return null;
  return (
    <button
      onClick={onToggle}
      className="flex items-center justify-center w-8 h-8 rounded-lg text-stone-500 hover:text-maroon-600 hover:bg-stone-100 transition-all flex-shrink-0"
      title="Open sidebar"
    >
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
        <path d="M3 12h18M3 6h18M3 18h18"/>
      </svg>
    </button>
  );
}

export default function FilterBar({
  activePerson, onPersonChange,
  activeMode, onModeChange,
  locked, sidebarOpen, onToggle,
}) {
  if (locked) {
    const personFilter = FILTERS.find(f => f.key === activePerson);
    return (
      <div className="bg-white border-b border-stone-200 flex-shrink-0">
        <div className="flex items-center gap-2 px-4 py-2.5">
          <SidebarToggle sidebarOpen={sidebarOpen} onToggle={onToggle} />
          {personFilter && (
            <span className="flex items-center gap-1.5 text-xs text-stone-600 font-medium">
              <span>{personFilter.icon}</span>
              {personFilter.label}
            </span>
          )}
          <span className="text-stone-300 text-xs mx-1">·</span>
          <span className="text-[11px] text-stone-400 italic">Start a new chat to change</span>
        </div>
      </div>
    );
  }

  return (
    <div className="bg-white border-b border-stone-200 flex-shrink-0">
      <div className="flex items-center gap-1.5 px-4 py-2.5 flex-wrap">
        <SidebarToggle sidebarOpen={sidebarOpen} onToggle={onToggle} />

        {/* Person filter pills */}
        {FILTERS.map(f => (
          <button
            key={f.key}
            onClick={() => {
              const next = activePerson === f.key ? "" : f.key;
              onPersonChange(next);
            }}
            className={`
              flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-medium transition-all border
              ${activePerson === f.key
                ? "bg-maroon-500 text-white border-maroon-500 shadow-sm"
                : "bg-stone-50 text-stone-600 border-stone-200 hover:border-saffron-500 hover:text-maroon-500"
              }
            `}
          >
            <span>{f.icon}</span>
            {f.label}
          </button>
        ))}
      </div>
    </div>
  );
}
