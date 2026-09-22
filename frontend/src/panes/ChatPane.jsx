import { useCallback, useEffect, useRef, useState } from "react";
import { clearHistory, fetchHistory, streamChat } from "../api.js";

const MODES = ["Concise", "Standard", "Unrestrained"];

function parseSources(raw) {
  if (!raw) return [];
  if (Array.isArray(raw)) return raw;
  try {
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

export default function ChatPane({ categoryId, docId, categoryName, docName, hasDocuments }) {
  const scope = docId ? "document" : categoryId ? "category" : null;
  const [mode, setMode] = useState("Standard");
  const [messages, setMessages] = useState([]);
  const [prompt, setPrompt] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const bottomRef = useRef(null);

  const loadHistory = useCallback(async () => {
    if (!scope) {
      setMessages([]);
      return;
    }
    if (scope === "category" && !hasDocuments) {
      setMessages([]);
      return;
    }
    try {
      setError("");
      setMessages(await fetchHistory({ docId, categoryId, scope }));
    } catch (exc) {
      setError(exc.message);
      setMessages([]);
    }
  }, [scope, docId, categoryId, hasDocuments]);

  useEffect(() => {
    loadHistory();
  }, [loadHistory]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const canChat = Boolean(scope) && (scope === "document" || hasDocuments) && !busy;
  const targetLabel = docName
    ? `PDF: ${docName}`
    : categoryName
      ? `Category: ${categoryName}`
      : "No selection";

  async function onClear() {
    if (!scope || busy) return;
    setBusy(true);
    setError("");
    try {
      await clearHistory({ docId, categoryId, scope });
      setMessages([]);
    } catch (exc) {
      setError(exc.message);
    } finally {
      setBusy(false);
    }
  }

  async function onSend(event) {
    event.preventDefault();
    const text = prompt.trim();
    if (!text || !canChat) return;
    setPrompt("");
    setError("");
    setBusy(true);
    setMessages((prev) => [
      ...prev,
      { role: "user", content: text },
      { role: "assistant", content: "" },
    ]);
    let assembled = "";
    try {
      await streamChat({
        prompt: text,
        mode,
        docId,
        categoryId,
        scope,
        onToken: (eventPayload) => {
          if (eventPayload.error) throw new Error(eventPayload.error);
          if (eventPayload.token) {
            assembled += eventPayload.token;
            setMessages((prev) => {
              const next = [...prev];
              next[next.length - 1] = { role: "assistant", content: assembled };
              return next;
            });
          }
        },
      });
    } catch (exc) {
      setError(exc.message);
    } finally {
      setBusy(false);
    }
  }

  if (!scope) {
    return (
      <main className="flex min-w-0 flex-1 items-center justify-center bg-navy px-8">
        <p className="text-center text-sm text-gold">
          Pick a category or a PDF on the left, then chat here.
        </p>
      </main>
    );
  }

  if (scope === "category" && !hasDocuments) {
    return (
      <main className="flex min-w-0 flex-1 items-center justify-center bg-navy px-8">
        <p className="text-center text-sm text-gold">
          {categoryName} has no PDFs yet. Upload one before chatting over the whole category.
        </p>
      </main>
    );
  }

  return (
    <main className="flex min-h-0 min-w-0 flex-1 flex-col bg-navy">
      <header className="flex flex-wrap items-center gap-3 border-b border-white/10 px-4 py-3">
        <p className="mr-auto text-xs text-gold">{targetLabel}</p>
        <label className="text-xs text-gold">
          Length
          <select
            className="ml-2 rounded-full border border-white/15 bg-navy-deep px-3 py-1 text-xs text-white"
            value={mode}
            disabled={busy}
            onChange={(event) => setMode(event.target.value)}
          >
            {MODES.map((item) => (
              <option key={item} value={item}>
                {item}
              </option>
            ))}
          </select>
        </label>
        <button
          type="button"
          className="rounded-full border border-gold/40 px-3 py-1 text-xs text-gold hover:bg-white/5 disabled:opacity-40"
          disabled={!canChat}
          onClick={onClear}
        >
          Clear Chat
        </button>
      </header>

      <div className="min-h-0 flex-1 space-y-3 overflow-y-auto p-5">
        {error ? <p className="text-sm text-rose-400">{error}</p> : null}
        {messages.length === 0 ? (
          <p className="text-sm text-white/50">Ask a question about the selected {scope}.</p>
        ) : (
          messages.map((message, index) => {
            const sources = parseSources(message.sources);
            return (
            <div
              key={`${message.role}-${index}-${message.id || 0}`}
              className={`max-w-3xl rounded-2xl px-4 py-3 text-sm whitespace-pre-wrap ${
                message.role === "user"
                  ? "ml-auto bg-cyan-pill text-navy-deep"
                  : "bg-navy-panel text-white"
              }`}
            >
              {message.content || (busy && index === messages.length - 1 ? "…" : "")}
              {message.role === "assistant" && sources.length > 0 ? (
                <p className="mt-2 border-t border-white/10 pt-2 text-xs text-white/50">
                  Sources: {sources.join(" · ")}
                </p>
              ) : null}
            </div>
            );
          })
        )}
        <div ref={bottomRef} />
      </div>

      <form className="flex gap-2 border-t border-white/10 p-4" onSubmit={onSend}>
        <input
          className="flex-1 rounded-full border border-white/15 bg-navy-deep px-4 py-3 text-sm outline-none focus:border-cyan-pill"
          placeholder="Ask about the selection…"
          value={prompt}
          disabled={!canChat}
          onChange={(event) => setPrompt(event.target.value)}
        />
        <button
          type="submit"
          className="rounded-full bg-cyan-pill px-4 py-3 text-sm font-medium text-navy-deep disabled:opacity-40"
          disabled={!canChat || !prompt.trim()}
        >
          Send
        </button>
      </form>
    </main>
  );
}
