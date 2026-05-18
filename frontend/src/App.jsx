import { useEffect, useState } from "react";
import { Routes, Route, Navigate } from "react-router-dom";
import { supabase } from "./supabaseClient";
import Auth from "./pages/Auth";
import Search from "./pages/Search";

export default function App() {
  const [session, setSession] = useState(undefined); // undefined = loading

  useEffect(() => {
    // Get initial session
    supabase.auth.getSession().then(({ data: { session } }) => {
      setSession(session);
    });

    // Listen for auth changes (login, logout, token refresh)
    const { data: { subscription } } = supabase.auth.onAuthStateChange(
      (_event, session) => setSession(session)
    );

    return () => subscription.unsubscribe();
  }, []);

  // Show nothing while checking auth to avoid flash
  if (session === undefined) {
    return (
      <div className="h-full flex items-center justify-center bg-stone-50">
        <span className="text-5xl animate-pulse">🪷</span>
      </div>
    );
  }

  return (
    <Routes>
      <Route
        path="/auth"
        element={session ? <Navigate to="/" replace /> : <Auth />}
      />
      <Route
        path="/*"
        element={session ? <Search session={session} /> : <Navigate to="/auth" replace />}
      />
    </Routes>
  );
}
