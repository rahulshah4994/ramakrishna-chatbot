import { useState } from "react";
import { supabase } from "../supabaseClient";

function formatText(text) {
  return text
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/\*(.+?)\*/g, "<em>$1</em>")
    .split(/\n{2,}/)
    .map(p => `<p class="mb-2 last:mb-0">${p.replace(/\n/g, "<br/>")}</p>`)
    .join("");
}

export default function MessageBubble({ message, userId }) {
  const isUser = message.role === "user";
  const [feedback, setFeedback]       = useState(null);
  const [showComment, setShowComment] = useState(false);
  const [comment, setComment]         = useState("");
  const [saving, setSaving]           = useState(false);

  async function submitFeedback(rating) {
    if (saving || !message.id || message.id.startsWith("streaming-")) return;
    setSaving(true);
    const payload = { message_id: message.id, user_id: userId, rating, comment: comment.trim() || null };
    if (feedback) {
      await supabase.from("feedback").update({ rating, comment: comment.trim() || null })
        .eq("message_id", message.id).eq("user_id", userId);
    } else {
      await supabase.from("feedback").insert(payload);
    }
    setFeedback(rating);
    setShowComment(false);
    setComment("");
    setSaving(false);
  }

  return (
    <div className={`flex gap-3 animate-fade-in ${isUser ? "flex-row-reverse" : "flex-row"}`}>

      {/* Avatar */}
      <div className={`w-8 h-8 rounded-full flex items-center justify-center text-sm flex-shrink-0 mt-0.5 ${
        isUser ? "bg-maroon-500" : "bg-saffron-50 border border-saffron-100"
      }`}>
        {isUser ? "🙏" : "🪷"}
      </div>

      {/* Bubble + extras */}
      <div className={`flex flex-col gap-2 max-w-[78%] ${isUser ? "items-end" : "items-start"}`}>

        {/* Message bubble */}
        <div className={`px-4 py-3 rounded-2xl text-sm leading-relaxed ${
          isUser
            ? "bg-maroon-500 text-white rounded-tr-sm"
            : "bg-white text-stone-800 border border-stone-200 shadow-sm rounded-tl-sm"
        }`}>
          {message.streaming && !message.content ? (
            <span className="inline-block w-0.5 h-4 bg-saffron-500 align-middle animate-blink" />
          ) : (
            <>
              <div dangerouslySetInnerHTML={{ __html: formatText(message.content) }} />
              {message.streaming && (
                <span className="inline-block w-0.5 h-4 bg-saffron-500 align-middle animate-blink ml-0.5" />
              )}
            </>
          )}
        </div>

        {/* Sources */}
        {!isUser && message.sources?.length > 0 && !message.streaming && (
          <div className="bg-saffron-50 border border-saffron-100 rounded-xl px-3.5 py-2.5 w-full">
            <div className="text-[10px] font-semibold text-stone-400 uppercase tracking-wider mb-1.5">
              📖 Sources
            </div>
            {[...new Map(message.sources.map(s => [s.url, s])).values()].map(s => (
              <a
                key={s.url}
                href={s.url}
                target="_blank"
                rel="noopener"
                className="block text-xs text-maroon-500 hover:text-maroon-600 truncate py-0.5 hover:underline"
                title={s.title}
              >
                {s.title || s.url}
              </a>
            ))}
          </div>
        )}

        {/* Feedback row */}
        {!isUser && !message.streaming && message.id && !message.id.startsWith("streaming-") && (
          <div className="flex items-center gap-2">
            <button
              onClick={() => submitFeedback("up")}
              disabled={saving}
              className={`flex items-center gap-1 px-2.5 py-1 rounded-full text-xs border transition-all ${
                feedback === "up"
                  ? "bg-emerald-50 border-emerald-300 text-emerald-700"
                  : "border-stone-200 text-stone-400 hover:border-emerald-300 hover:text-emerald-600 hover:bg-emerald-50"
              }`}
            >
              👍 <span>Helpful</span>
            </button>
            <button
              onClick={() => setShowComment(true)}
              disabled={saving}
              className={`flex items-center gap-1 px-2.5 py-1 rounded-full text-xs border transition-all ${
                feedback === "down"
                  ? "bg-red-50 border-red-300 text-red-600"
                  : "border-stone-200 text-stone-400 hover:border-red-300 hover:text-red-500 hover:bg-red-50"
              }`}
            >
              👎 <span>Not helpful</span>
            </button>
            {feedback && (
              <span className="text-[11px] text-stone-400">
                {feedback === "up" ? "Thanks!" : "Thanks for the feedback."}
              </span>
            )}
          </div>
        )}

        {/* Comment box */}
        {showComment && (
          <div className="w-full bg-white border border-stone-200 rounded-xl p-3 shadow-sm">
            <p className="text-xs text-stone-500 mb-2">What was wrong or missing? (optional)</p>
            <textarea
              value={comment}
              onChange={e => setComment(e.target.value)}
              rows={2}
              placeholder="Tell us what could be improved…"
              className="w-full text-xs text-stone-700 border border-stone-200 rounded-lg px-3 py-2 focus:outline-none focus:border-saffron-500 focus:ring-2 focus:ring-saffron-500/20 resize-none transition-all"
            />
            <div className="flex gap-2 mt-2">
              <button
                onClick={() => submitFeedback("down")}
                disabled={saving}
                className="px-3 py-1.5 bg-maroon-500 hover:bg-maroon-600 text-white text-xs font-medium rounded-lg transition-all disabled:opacity-60"
              >
                Submit
              </button>
              <button
                onClick={() => setShowComment(false)}
                className="px-3 py-1.5 border border-stone-200 text-stone-500 text-xs rounded-lg hover:bg-stone-50 transition-all"
              >
                Cancel
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
