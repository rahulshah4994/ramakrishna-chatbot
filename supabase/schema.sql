-- ═══════════════════════════════════════════════════════════════════
--  Ramakrishna–Vivekananda Chatbot — Supabase Schema
--
--  Run this in the Supabase SQL Editor:
--  Dashboard → SQL Editor → New query → paste → Run
-- ═══════════════════════════════════════════════════════════════════


-- ─── Sessions ─────────────────────────────────────────────────────
-- One row per conversation thread per user.

CREATE TABLE public.sessions (
  id         UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id    UUID        NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
  title      TEXT        NOT NULL DEFAULT 'New conversation',
  person     TEXT,       -- 'vivekananda' | 'ramakrishna' | 'sarada' | null
  mode       TEXT        NOT NULL DEFAULT 'qa',  -- 'qa' | 'converse'
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);


-- ─── Messages ─────────────────────────────────────────────────────
-- Every turn (user + assistant) in a session.

CREATE TABLE public.messages (
  id         UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
  session_id UUID        NOT NULL REFERENCES public.sessions(id) ON DELETE CASCADE,
  role       TEXT        NOT NULL CHECK (role IN ('user', 'assistant')),
  content    TEXT        NOT NULL,
  sources    JSONB,      -- [{title, url}, …] from RAG retrieval
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);


-- ─── Feedback ─────────────────────────────────────────────────────
-- Thumbs up/down + optional comment on any assistant message.

CREATE TABLE public.feedback (
  id         UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
  message_id UUID        NOT NULL REFERENCES public.messages(id) ON DELETE CASCADE,
  user_id    UUID        NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
  rating     TEXT        NOT NULL CHECK (rating IN ('up', 'down')),
  comment    TEXT,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  UNIQUE (message_id, user_id)  -- one rating per message per user
);


-- ─── Indexes ──────────────────────────────────────────────────────

CREATE INDEX idx_sessions_user     ON public.sessions(user_id, updated_at DESC);
CREATE INDEX idx_messages_session  ON public.messages(session_id, created_at ASC);
CREATE INDEX idx_feedback_message  ON public.feedback(message_id);


-- ─── Auto-update sessions.updated_at ──────────────────────────────

CREATE OR REPLACE FUNCTION public.touch_updated_at()
RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
  NEW.updated_at = NOW();
  RETURN NEW;
END;
$$;

CREATE TRIGGER sessions_touch_updated_at
  BEFORE UPDATE ON public.sessions
  FOR EACH ROW EXECUTE FUNCTION public.touch_updated_at();


-- ─── Row Level Security ───────────────────────────────────────────
-- Users can only read and write their own data.

ALTER TABLE public.sessions ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.messages ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.feedback ENABLE ROW LEVEL SECURITY;

-- Sessions: full access to own rows only
CREATE POLICY "sessions: own rows"
  ON public.sessions FOR ALL
  USING (auth.uid() = user_id)
  WITH CHECK (auth.uid() = user_id);

-- Messages: access via session ownership
CREATE POLICY "messages: own session"
  ON public.messages FOR ALL
  USING (
    session_id IN (
      SELECT id FROM public.sessions WHERE user_id = auth.uid()
    )
  )
  WITH CHECK (
    session_id IN (
      SELECT id FROM public.sessions WHERE user_id = auth.uid()
    )
  );

-- Feedback: own rows only
CREATE POLICY "feedback: own rows"
  ON public.feedback FOR ALL
  USING (auth.uid() = user_id)
  WITH CHECK (auth.uid() = user_id);
