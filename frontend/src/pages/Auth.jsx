import { useState } from "react";
import { supabase } from "../supabaseClient";

export default function Auth() {
  const [tab, setTab]             = useState("login");
  const [email, setEmail]         = useState("");
  const [password, setPassword]   = useState("");
  const [confirm, setConfirm]     = useState("");
  const [loading, setLoading]     = useState(false);
  const [message, setMessage]     = useState(null);

  async function handleSubmit(e) {
    e.preventDefault();
    setMessage(null);
    if (tab === "signup" && password !== confirm) {
      setMessage({ type: "error", text: "Passwords do not match." });
      return;
    }
    setLoading(true);
    let error;
    if (tab === "login") {
      ({ error } = await supabase.auth.signInWithPassword({ email, password }));
    } else {
      ({ error } = await supabase.auth.signUp({ email, password }));
      if (!error) {
        setEmail("");
        setPassword("");
        setConfirm("");
        setMessage({ type: "success", text: "Check your email to confirm your account." });
        setLoading(false);
        return;
      }
    }
    if (error) setMessage({ type: "error", text: error.message });
    setLoading(false);
  }

  async function handleGoogle() {
    setLoading(true);
    const { error } = await supabase.auth.signInWithOAuth({
      provider: "google",
      options: { redirectTo: window.location.origin },
    });
    if (error) { setMessage({ type: "error", text: error.message }); setLoading(false); }
  }

  return (
    <div className="flex min-h-screen">

      {/* ── Left decorative panel (hidden on mobile) ── */}
      <div className="hidden lg:flex lg:w-[46%] bg-gradient-to-br from-maroon-800 via-maroon-600 to-maroon-400 flex-col items-center justify-center p-14 text-white relative overflow-hidden">
        {/* Subtle radial glow */}
        <div className="absolute inset-0 bg-[radial-gradient(ellipse_at_top_left,rgba(232,131,42,0.18),transparent_60%)]" />

        <div className="relative z-10 max-w-sm text-center">
          <div className="text-7xl mb-6 drop-shadow-lg">🪷</div>
          <h1 className="font-serif text-3xl leading-snug text-saffron-400 mb-4">
            Sri Ramakrishna,<br />Swami Vivekananda<br />&amp; Ma Sarada Devi
          </h1>
          <p className="text-white/60 text-sm leading-relaxed font-light mb-10">
            Explore the timeless wisdom of the Ramakrishna tradition through an AI-powered guide grounded in primary sources.
          </p>

          <blockquote className="border-l-2 border-saffron-500 pl-5 text-left">
            <p className="text-white/75 font-serif italic text-[15px] leading-relaxed">
              "Take up one idea. Make that one idea your life — think of it, dream of it, live on that idea. Let the brain, muscles, nerves, every part of your body, be full of that idea, and just leave every other idea alone."
            </p>
            <footer className="mt-3 text-saffron-400 text-xs font-medium not-italic">
              — Swami Vivekananda
            </footer>
          </blockquote>
        </div>
      </div>

      {/* ── Right form panel ── */}
      <div className="flex-1 flex items-center justify-center bg-stone-50 p-6">
        <div className="w-full max-w-md">

          {/* Mobile header */}
          <div className="lg:hidden text-center mb-8">
            <div className="text-5xl mb-3">🪷</div>
            <h1 className="font-serif text-xl text-maroon-500">Sri Ramakrishna, Swami Vivekananda &amp; Ma Sarada Devi</h1>
          </div>

          <div className="bg-white rounded-2xl shadow-sm border border-stone-200 p-8">
            <h2 className="text-xl font-semibold text-stone-800 mb-1">
              {tab === "login" ? "Welcome back" : "Create your account"}
            </h2>
            <p className="text-sm text-stone-500 mb-6">
              {tab === "login" ? "Sign in to continue your conversations." : "Start exploring the teachings."}
            </p>

            {/* Tabs */}
            <div className="flex gap-1 bg-stone-100 rounded-lg p-1 mb-6">
              {["login", "signup"].map(t => (
                <button
                  key={t}
                  onClick={() => { setTab(t); setMessage(null); setConfirm(""); }}
                  className={`flex-1 py-1.5 rounded-md text-sm font-medium transition-all ${
                    tab === t
                      ? "bg-white shadow-sm text-stone-800"
                      : "text-stone-500 hover:text-stone-700"
                  }`}
                >
                  {t === "login" ? "Sign in" : "Sign up"}
                </button>
              ))}
            </div>

            {/* Email + password form */}
            <form onSubmit={handleSubmit} className="space-y-4">
              <div>
                <label className="block text-xs font-medium text-stone-600 mb-1.5">Email</label>
                <input
                  type="email"
                  value={email}
                  onChange={e => setEmail(e.target.value)}
                  placeholder="you@example.com"
                  required
                  autoComplete="email"
                  className="w-full px-3.5 py-2.5 border border-stone-200 rounded-xl text-sm text-stone-800 placeholder-stone-400 focus:outline-none focus:border-saffron-500 focus:ring-2 focus:ring-saffron-500/20 transition-all"
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-stone-600 mb-1.5">Password</label>
                <input
                  type="password"
                  value={password}
                  onChange={e => setPassword(e.target.value)}
                  placeholder={tab === "signup" ? "Min. 6 characters" : "Your password"}
                  required
                  minLength={6}
                  autoComplete={tab === "login" ? "current-password" : "new-password"}
                  className="w-full px-3.5 py-2.5 border border-stone-200 rounded-xl text-sm text-stone-800 placeholder-stone-400 focus:outline-none focus:border-saffron-500 focus:ring-2 focus:ring-saffron-500/20 transition-all"
                />
              </div>

              {tab === "signup" && (
                <div>
                  <label className="block text-xs font-medium text-stone-600 mb-1.5">Confirm password</label>
                  <input
                    type="password"
                    value={confirm}
                    onChange={e => setConfirm(e.target.value)}
                    placeholder="Re-enter your password"
                    required
                    minLength={6}
                    autoComplete="new-password"
                    className="w-full px-3.5 py-2.5 border border-stone-200 rounded-xl text-sm text-stone-800 placeholder-stone-400 focus:outline-none focus:border-saffron-500 focus:ring-2 focus:ring-saffron-500/20 transition-all"
                  />
                </div>
              )}

              {message && (
                <div className={`px-4 py-3 rounded-xl text-sm ${
                  message.type === "error"
                    ? "bg-red-50 text-red-700 border border-red-200"
                    : "bg-green-50 text-green-700 border border-green-200"
                }`}>
                  {message.text}
                </div>
              )}

              <button
                type="submit"
                disabled={loading}
                className="w-full py-2.5 bg-maroon-500 hover:bg-maroon-600 text-white font-semibold text-sm rounded-xl transition-all disabled:opacity-60 disabled:cursor-not-allowed"
              >
                {loading ? "Please wait…" : tab === "login" ? "Sign in" : "Create account"}
              </button>
            </form>
          </div>
        </div>
      </div>
    </div>
  );
}
