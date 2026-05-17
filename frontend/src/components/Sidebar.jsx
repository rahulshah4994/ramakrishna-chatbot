import { useState } from "react";

const PERSON_ICONS = { vivekananda: "🧘", ramakrishna: "🪷", sarada: "🌸" };

function relativeDate(iso) {
  const diff = Date.now() - new Date(iso).getTime();
  const days = Math.floor(diff / 86400000);
  if (days === 0) return "Today";
  if (days === 1) return "Yesterday";
  if (days < 7)  return `${days}d ago`;
  return new Date(iso).toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

export default function Sidebar({ sessions, currentSessionId, onSelect, onNew, onDelete, onSignOut, open, onToggle, user }) {
  const [confirmDelete, setConfirmDelete] = useState(null);

  return (
    <>
      {/* Mobile overlay */}
      {open && (
        <div
          className="lg:hidden fixed inset-0 bg-black/50 z-40 backdrop-blur-sm"
          onClick={onToggle}
        />
      )}

      {/* Sidebar */}
      <aside className={`
        flex flex-col bg-maroon-800 text-white flex-shrink-0 z-50
        transition-all duration-200 ease-in-out overflow-hidden
        ${open ? "w-64" : "w-0"}
        max-lg:fixed max-lg:h-full
      `}>

        {/* Header */}
        <div className="flex items-center justify-between px-4 py-4 border-b border-white/10 flex-shrink-0">
          <div className="flex items-center gap-2.5">
            <span className="text-xl">🪷</span>
            <span className="text-sm font-semibold text-saffron-400 tracking-wide whitespace-nowrap">
              Chatbot
            </span>
          </div>
          <button
            onClick={onToggle}
            className="text-white/40 hover:text-white/80 transition-colors p-1 rounded"
            title="Collapse sidebar"
          >
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M15 18l-6-6 6-6"/>
            </svg>
          </button>
        </div>

        {/* New chat button */}
        <div className="px-3 pt-3 pb-1 flex-shrink-0">
          <button
            onClick={onNew}
            className="w-full flex items-center gap-2 px-3 py-2.5 rounded-xl bg-white/10 hover:bg-white/15 border border-white/15 text-sm font-medium transition-all text-white/90 whitespace-nowrap"
          >
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
              <path d="M12 5v14M5 12h14"/>
            </svg>
            New conversation
          </button>
        </div>

        {/* Sessions list */}
        <div className="flex-1 overflow-y-auto py-2 px-2 scrollbar-thin">
          {sessions.length === 0 && (
            <p className="text-white/35 text-xs text-center py-8 px-4 leading-relaxed">
              No conversations yet.<br />Start one above.
            </p>
          )}

          {sessions.map(s => (
            <div
              key={s.id}
              onClick={() => onSelect(s)}
              className={`
                group flex items-center gap-2 px-2.5 py-2 rounded-xl cursor-pointer mb-0.5 transition-all
                ${s.id === currentSessionId ? "bg-white/15" : "hover:bg-white/8"}
              `}
            >
              <span className="text-base flex-shrink-0">{PERSON_ICONS[s.person] || "💬"}</span>
              <div className="flex-1 min-w-0">
                <div className="text-[13px] text-white/85 truncate font-medium leading-tight">
                  {s.title}
                </div>
                <div className="text-[11px] text-white/35 mt-0.5">{relativeDate(s.updated_at)}</div>
              </div>

              {confirmDelete === s.id ? (
                <div className="flex gap-1 flex-shrink-0" onClick={e => e.stopPropagation()}>
                  <button
                    onClick={() => { onDelete(s.id); setConfirmDelete(null); }}
                    className="px-2 py-0.5 bg-red-500 hover:bg-red-600 rounded text-xs font-medium"
                  >Del</button>
                  <button
                    onClick={() => setConfirmDelete(null)}
                    className="px-2 py-0.5 bg-white/15 hover:bg-white/25 rounded text-xs"
                  >×</button>
                </div>
              ) : (
                <button
                  onClick={e => { e.stopPropagation(); setConfirmDelete(s.id); }}
                  className="opacity-0 group-hover:opacity-100 text-white/40 hover:text-red-400 transition-all p-0.5 flex-shrink-0 text-xs"
                >✕</button>
              )}
            </div>
          ))}
        </div>

        {/* User footer */}
        <div className="flex items-center gap-2.5 px-3.5 py-3 border-t border-white/10 flex-shrink-0">
          <div className="w-7 h-7 rounded-full bg-saffron-500 flex items-center justify-center text-xs font-bold flex-shrink-0">
            {(user?.email?.[0] || "U").toUpperCase()}
          </div>
          <div className="flex-1 min-w-0">
            <div className="text-[11px] text-white/50 truncate">{user?.email}</div>
          </div>
          <button
            onClick={onSignOut}
            title="Sign out"
            className="text-white/35 hover:text-white/70 transition-colors flex-shrink-0 text-sm"
          >
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4M16 17l5-5-5-5M21 12H9"/>
            </svg>
          </button>
        </div>
      </aside>

    </>
  );
}
