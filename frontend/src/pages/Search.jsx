import { useState, useEffect, useCallback } from "react";
import { supabase } from "../supabaseClient";
import Sidebar from "../components/Sidebar";
import SearchView from "../components/SearchView";
import FilterBar from "../components/FilterBar";

export default function Search({ session }) {
  const [history, setHistory]           = useState([]);
  const [activePerson, setActivePerson] = useState("");
  const [sidebarOpen, setSidebarOpen]   = useState(true);
  const [initialQuery, setInitialQuery] = useState(null);

  const loadHistory = useCallback(async () => {
    const { data } = await supabase
      .from("sessions")
      .select("id, title, person, updated_at")
      .order("updated_at", { ascending: false });
    if (data) setHistory(data);
  }, []);

  useEffect(() => { loadHistory(); }, [loadHistory]);

  // Called by SearchView when the user submits a fresh search.
  async function recordSearch(query, person) {
    const { data } = await supabase
      .from("sessions")
      .insert({
        user_id: session.user.id,
        title:   query.slice(0, 80),
        person:  person || null,
      })
      .select()
      .single();
    if (data) setHistory(prev => [data, ...prev]);
  }

  // Sidebar: click a past search to re-run it.
  function openPastSearch(s) {
    setActivePerson(s.person || "");
    // Use object wrapper so identical queries re-trigger the effect
    setInitialQuery({ q: s.title, t: Date.now() });
  }

  function newSearch() {
    setInitialQuery({ q: "", t: Date.now() });
  }

  async function deleteFromHistory(id) {
    await supabase.from("sessions").delete().eq("id", id);
    setHistory(prev => prev.filter(s => s.id !== id));
  }

  async function signOut() {
    await supabase.auth.signOut();
  }

  return (
    <div className="flex h-full overflow-hidden bg-stone-50">
      <Sidebar
        items={history}
        onSelect={openPastSearch}
        onNew={newSearch}
        onDelete={deleteFromHistory}
        onSignOut={signOut}
        open={sidebarOpen}
        onToggle={() => setSidebarOpen(o => !o)}
        user={session.user}
      />

      <div className="flex flex-col flex-1 min-w-0 overflow-hidden">
        <FilterBar
          activePerson={activePerson}
          onPersonChange={setActivePerson}
          sidebarOpen={sidebarOpen}
          onToggle={() => setSidebarOpen(o => !o)}
        />
        <SearchView
          activePerson={activePerson}
          session={session}
          initialQuery={initialQuery}
          onSearch={recordSearch}
        />
      </div>
    </div>
  );
}
