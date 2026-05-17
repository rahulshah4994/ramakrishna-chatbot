import { useState, useEffect, useCallback } from "react";
import { supabase } from "../supabaseClient";
import Sidebar from "../components/Sidebar";
import ChatWindow from "../components/ChatWindow";
import SearchView from "../components/SearchView";
import FilterBar from "../components/FilterBar";

const API_BASE = import.meta.env.VITE_API_URL || "/api";

export default function Chat({ session }) {
  const [sessions, setSessions]         = useState([]);
  const [currentSession, setCurrentSession] = useState(null);
  const [messages, setMessages]         = useState([]);
  const [isStreaming, setIsStreaming]   = useState(false);
  const [activePerson, setActivePerson] = useState("");
  const [activeMode, setActiveMode]     = useState("qa");
  const [sidebarOpen, setSidebarOpen]   = useState(true);

  function handlePersonChange(person) {
    setActivePerson(person);
    if (!person) setActiveMode("qa");
  }

  function handleModeChange(mode) {
    if (mode === "converse" && !activePerson) return; // guard: converse needs a persona
    setActiveMode(mode);
    setMessages([]);
    setCurrentSession(null);
  }

  // ── Load sessions list ──────────────────────────────────────────
  const loadSessions = useCallback(async () => {
    const { data } = await supabase
      .from("sessions")
      .select("id, title, person, mode, updated_at")
      .order("updated_at", { ascending: false });
    if (data) setSessions(data);
  }, []);

  useEffect(() => { loadSessions(); }, [loadSessions]);

  // ── Load messages for selected session ─────────────────────────
  async function openSession(s) {
    setCurrentSession(s);
    setActivePerson(s.person || "");
    const { data } = await supabase
      .from("messages")
      .select("id, role, content, sources, created_at")
      .eq("session_id", s.id)
      .order("created_at", { ascending: true });
    setMessages(data || []);
  }

  // ── Create a new session ────────────────────────────────────────
  async function newSession() {
    const { data, error } = await supabase
      .from("sessions")
      .insert({ user_id: session.user.id, title: "New conversation",
                person: activePerson || null, mode: activeMode })
      .select()
      .single();
    if (!error && data) {
      setSessions(prev => [data, ...prev]);
      setCurrentSession(data);
      setMessages([]);
    }
  }

  // ── Delete a session ────────────────────────────────────────────
  async function deleteSession(sessionId) {
    await supabase.from("messages").delete().eq("session_id", sessionId);
    await supabase.from("sessions").delete().eq("id", sessionId);
    setSessions(prev => prev.filter(s => s.id !== sessionId));
    if (currentSession?.id === sessionId) {
      setCurrentSession(null);
      setMessages([]);
    }
  }

  // ── Send a message ──────────────────────────────────────────────
  async function sendMessage(question) {
    if (!question.trim() || isStreaming) return;

    // Ensure a session exists
    let sess = currentSession;
    if (!sess) {
      const { data, error } = await supabase
        .from("sessions")
        .insert({ user_id: session.user.id,
                  title: question.slice(0, 60),
                  person: activePerson || null,
                  mode: activeMode })
        .select()
        .single();
      if (error || !data) return;
      sess = data;
      setCurrentSession(data);
      setSessions(prev => [data, ...prev]);
    }

    // Save & display user message
    const { data: userMsg } = await supabase
      .from("messages")
      .insert({ session_id: sess.id, role: "user", content: question })
      .select()
      .single();
    if (userMsg) setMessages(prev => [...prev, userMsg]);

    // Update session title from first message
    if (messages.length === 0) {
      await supabase.from("sessions")
        .update({ title: question.slice(0, 60) })
        .eq("id", sess.id);
      setSessions(prev => prev.map(s =>
        s.id === sess.id ? { ...s, title: question.slice(0, 60) } : s
      ));
    }

    // Build conversation history for the API (last 10 turns)
    const history = messages.slice(-10).map(m => ({
      role: m.role === "assistant" ? "assistant" : "user",
      content: m.content,
    }));

    // Placeholder bot message for streaming
    const placeholderId = "streaming-" + Date.now();
    setMessages(prev => [...prev, {
      id: placeholderId, role: "assistant", content: "", sources: [], streaming: true
    }]);
    setIsStreaming(true);

    let fullText = "";
    let sources  = [];

    try {
      const resp = await fetch(`${API_BASE}/chat`, {
        method: "POST",
        headers: {
          "Content-Type":  "application/json",
          "Authorization": `Bearer ${session.access_token}`,
        },
        body: JSON.stringify({
          question,
          history,
          person: activePerson || null,
          mode:   activeMode,
        }),
      });

      if (!resp.ok) throw new Error(`API error ${resp.status}`);

      const reader  = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer    = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const lines = buffer.split("\n\n");
        buffer = lines.pop();

        for (const line of lines) {
          if (!line.startsWith("data: ")) continue;
          const payload = JSON.parse(line.slice(6));
          if (payload.delta) {
            fullText += payload.delta;
            setMessages(prev => prev.map(m =>
              m.id === placeholderId ? { ...m, content: fullText } : m
            ));
          }
          if (payload.done) sources = payload.sources || [];
        }
      }
    } catch (err) {
      fullText = `⚠ Error: ${err.message}`;
    }

    // Save completed assistant message to Supabase
    const { data: botMsg } = await supabase
      .from("messages")
      .insert({ session_id: sess.id, role: "assistant",
                content: fullText, sources })
      .select()
      .single();

    // Replace streaming placeholder with saved message
    setMessages(prev => prev.map(m =>
      m.id === placeholderId ? (botMsg || { ...m, content: fullText, sources, streaming: false }) : m
    ));

    // Bump session updated_at
    await supabase.from("sessions")
      .update({ updated_at: new Date().toISOString() })
      .eq("id", sess.id);

    setIsStreaming(false);
  }

  // ── Sign out ────────────────────────────────────────────────────
  async function signOut() {
    await supabase.auth.signOut();
  }

  return (
    <div className="flex h-full overflow-hidden bg-stone-50">
      <Sidebar
        sessions={sessions}
        currentSessionId={currentSession?.id}
        onSelect={openSession}
        onNew={newSession}
        onDelete={deleteSession}
        onSignOut={signOut}
        open={sidebarOpen}
        onToggle={() => setSidebarOpen(o => !o)}
        user={session.user}
      />

      <div className="flex flex-col flex-1 min-w-0 overflow-hidden">
        <FilterBar
          activePerson={activePerson}
          onPersonChange={handlePersonChange}
          activeMode={activeMode}
          onModeChange={handleModeChange}
          locked={activeMode === "converse" && messages.length > 0}
          sidebarOpen={sidebarOpen}
          onToggle={() => setSidebarOpen(o => !o)}
        />
        {activeMode === "qa" ? (
          <SearchView
            activePerson={activePerson}
            session={session}
          />
        ) : (
          <ChatWindow
            messages={messages}
            isStreaming={isStreaming}
            onSend={sendMessage}
            activePerson={activePerson}
            activeMode={activeMode}
            userId={session.user.id}
          />
        )}
      </div>
    </div>
  );
}
