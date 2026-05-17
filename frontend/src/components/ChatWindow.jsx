import { useEffect, useRef, useState } from "react";
import MessageBubble from "./MessageBubble";

const PERSONA_PLACEHOLDERS = {
  vivekananda: "Ask Swami Vivekananda a question…",
  ramakrishna: "Ask Sri Ramakrishna a question…",
  sarada:      "Ask Ma Sarada a question…",
};

const PERSONA_LABELS = {
  vivekananda: "Swami Vivekananda",
  ramakrishna: "Sri Ramakrishna",
  sarada:      "Ma Sarada",
};

export default function ChatWindow({ messages, isStreaming, onSend, activePerson, activeMode, userId }) {
  const [input, setInput] = useState("");
  const bottomRef         = useRef(null);
  const textareaRef       = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  function handleInput(e) {
    setInput(e.target.value);
    e.target.style.height = "auto";
    e.target.style.height = Math.min(e.target.scrollHeight, 130) + "px";
  }

  function handleKeyDown(e) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      submit();
    }
  }

  function submit() {
    if (!input.trim() || isStreaming) return;
    onSend(input.trim());
    setInput("");
    if (textareaRef.current) textareaRef.current.style.height = "auto";
  }

  const placeholder = activeMode === "converse" && activePerson
    ? PERSONA_PLACEHOLDERS[activePerson]
    : activePerson
      ? `Ask about the teachings of ${PERSONA_LABELS[activePerson]}…`
      : "Ask about the teachings of Sri Ramakrishna or Swami Vivekananda…";

  return (
    <div className="flex flex-col flex-1 min-h-0 bg-stone-50">

      {/* Messages area */}
      <div className="flex-1 overflow-y-auto scrollbar-thin px-4 py-6">
        <div className="max-w-2xl mx-auto flex flex-col gap-5">

          {/* Welcome card */}
          {messages.length === 0 && (
            <div className="bg-white rounded-2xl border border-stone-200 shadow-sm p-6 text-center animate-fade-in">
              <div className="text-3xl mb-3">🪷</div>
              <p className="text-sm font-serif text-maroon-500 font-semibold mb-1">॥ Jai Sri Ramakrishna ॥</p>
              <p className="text-sm text-stone-500 leading-relaxed mb-4">
                Ask any question about the teachings of <strong className="text-stone-700">Sri Ramakrishna</strong>,{" "}
                <strong className="text-stone-700">Swami Vivekananda</strong>, and{" "}
                <strong className="text-stone-700">Ma Sarada Devi</strong>.
              </p>
              <blockquote className="border-l-2 border-saffron-500 pl-4 text-left text-sm font-serif italic text-stone-500 mb-5">
                "The more we come out and do good to others, the more our hearts will be purified,
                and God will be in them."
                <span className="block text-xs not-italic text-stone-400 mt-1">— Swami Vivekananda</span>
              </blockquote>

              {/* Resources banner */}
              <div className="mt-2 rounded-xl bg-stone-50 border border-stone-200 px-4 py-3 text-left">
                <p className="text-xs font-semibold text-stone-500 uppercase tracking-wide mb-2">Sources</p>
                <ul className="space-y-1.5">
                  {[
                    { label: "The Gospel of Sri Ramakrishna", url: "https://www.ramakrishnavivekananda.info/gospel/gospel.htm" },
                    { label: "Sri Ramakrishna — The Great Master", url: "https://www.ramakrishnavivekananda.info/sriramakrishna_thegreatmaster/srk_tgm_content.htm" },
                    { label: "Parables of Sri Ramakrishna", url: "https://www.ramakrishnavivekananda.info/parables/1.htm" },
                    { label: "Complete Works of Swami Vivekananda", url: "https://www.ramakrishnavivekananda.info/vivekananda/complete_works.htm" },
                    { label: "Swami Vivekananda — His Life and Legacy", url: "https://www.ramakrishnavivekananda.info/vivekananda_biography/vivekananda_biography.htm" },
                    { label: "Swami Vivekananda in the East and West", url: "https://www.ramakrishnavivekananda.info/swamieastwest/ew_sv_contents.html" },
                    { label: "God and His Manifestations", url: "https://www.ramakrishnavivekananda.info/ghm_book/index.htm" },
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
                <p className="text-[11px] text-stone-400 mt-2">
                  All answers are grounded strictly in these texts via{" "}
                  <a href="https://www.ramakrishnavivekananda.info" target="_blank" rel="noopener"
                     className="hover:text-maroon-500 hover:underline">
                    ramakrishnavivekananda.info
                  </a>.
                </p>
              </div>
            </div>
          )}

          {/* Messages */}
          {messages.map(m => (
            <MessageBubble key={m.id} message={m} userId={userId} />
          ))}

          <div ref={bottomRef} />
        </div>
      </div>

      {/* Input bar */}
      <div className="flex-shrink-0 border-t border-stone-200 bg-white px-4 py-3">
        <div className="max-w-2xl mx-auto">
          <div className="flex items-end gap-3 bg-stone-50 border border-stone-200 focus-within:border-saffron-500 focus-within:ring-2 focus-within:ring-saffron-500/20 rounded-2xl px-4 py-2 transition-all">
            <textarea
              ref={textareaRef}
              value={input}
              onChange={handleInput}
              onKeyDown={handleKeyDown}
              placeholder={placeholder}
              disabled={isStreaming}
              rows={1}
              className="flex-1 bg-transparent text-sm text-stone-800 placeholder-stone-400 outline-none resize-none max-h-32 py-1.5 disabled:opacity-60"
            />
            <button
              onClick={submit}
              disabled={isStreaming || !input.trim()}
              className="w-9 h-9 flex-shrink-0 flex items-center justify-center bg-saffron-500 hover:bg-saffron-600 disabled:bg-stone-300 text-white rounded-xl transition-all active:scale-95 mb-0.5"
              title="Send"
            >
              <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor">
                <path d="M2.01 21 23 12 2.01 3 2 10l15 2-15 2z"/>
              </svg>
            </button>
          </div>
          <p className="text-center text-[11px] text-stone-400 mt-2">
            Enter to send · Shift+Enter for new line
          </p>
        </div>
      </div>
    </div>
  );
}
