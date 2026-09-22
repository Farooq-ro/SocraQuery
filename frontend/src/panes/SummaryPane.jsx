import { useEffect, useState } from "react";
import { fetchStudy, fetchTopicSummary } from "../api.js";

export default function SummaryPane({ docId, docName }) {
  const [topics, setTopics] = useState([]);
  const [topic, setTopic] = useState("");
  const [summary, setSummary] = useState(null);
  const [loadingTopics, setLoadingTopics] = useState(false);
  const [loadingSummary, setLoadingSummary] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!docId) {
      setTopics([]);
      setTopic("");
      setSummary(null);
      return;
    }
    let cancelled = false;
    setLoadingTopics(true);
    setError("");
    fetchStudy(docId)
      .then((data) => {
        if (cancelled) return;
        const list = data.topics || [];
        setTopics(list);
        setTopic(list[0] || "");
        setSummary(null);
      })
      .catch((exc) => {
        if (!cancelled) setError(exc.message);
      })
      .finally(() => {
        if (!cancelled) setLoadingTopics(false);
      });
    return () => {
      cancelled = true;
    };
  }, [docId]);

  useEffect(() => {
    setSummary(null);
  }, [topic]);

  async function onGenerateSummary() {
    if (!docId || !topic) return;
    setLoadingSummary(true);
    setError("");
    try {
      const payload = await fetchTopicSummary(docId, topic);
      setSummary(payload);
    } catch (exc) {
      setError(exc.message);
      setSummary(null);
    } finally {
      setLoadingSummary(false);
    }
  }

  if (!docId) {
    return (
      <main className="flex min-w-0 flex-1 items-center justify-center bg-navy px-8">
        <p className="text-center text-sm text-gold">
          Pick a PDF on the left to generate topic summaries.
        </p>
      </main>
    );
  }

  const card = summary?.card;

  return (
    <main className="flex min-h-0 min-w-0 flex-1 flex-col bg-navy">
      <header className="border-b border-white/10 px-5 py-4">
        <p className="text-xs text-gold">{docName || "Document"}</p>
        <h2 className="mt-1 text-lg font-semibold text-gold">Summary</h2>
        <p className="mt-1 text-xs leading-5 text-white/60">
          Condensed study notes per topic. Long sections use the local LLM; short text is returned
          verbatim.
        </p>
        <label className="mt-3 block text-xs text-gold">
          Topic
          <select
            className="mt-1 w-full max-w-md rounded-lg border border-white/15 bg-navy-deep px-3 py-2 text-sm text-white"
            value={topic}
            disabled={loadingTopics || !topics.length}
            onChange={(event) => setTopic(event.target.value)}
          >
            {topics.map((item) => (
              <option key={item} value={item}>
                {item}
              </option>
            ))}
          </select>
        </label>
        <button
          type="button"
          className="mt-3 rounded-full bg-cyan-pill px-5 py-2 text-sm font-medium text-navy-deep disabled:opacity-40"
          disabled={loadingSummary || loadingTopics || !topic}
          onClick={onGenerateSummary}
        >
          {loadingSummary ? "Generating summary…" : "Generate summary"}
        </button>
      </header>

      <div className="min-h-0 flex-1 overflow-y-auto px-5 py-4">
        {error ? <p className="text-sm text-rose-400">{error}</p> : null}
        {!loadingTopics && topics.length === 0 ? (
          <p className="text-sm text-gold">No topics available for this document.</p>
        ) : null}
        {summary ? (
          <article className="rounded-xl border border-white/10 bg-navy-panel p-4">
            <h3 className="text-base font-semibold text-gold">{summary.topic}</h3>
            {summary.pages ? (
              <p className="mt-1 text-xs text-white/60">{summary.pages}</p>
            ) : null}
            {card ? (
              <div className="mt-3 flex flex-wrap gap-2 text-xs">
                <span className="rounded-full bg-navy-deep px-3 py-1 text-white/80">
                  Importance {card.importance ?? "—"}
                </span>
                <span className="rounded-full bg-navy-deep px-3 py-1 text-white/80">
                  Difficulty {card.difficulty ?? "—"}
                </span>
                {card.cluster ? (
                  <span className="rounded-full bg-navy-deep px-3 py-1 text-white/80">
                    {card.cluster}
                  </span>
                ) : null}
              </div>
            ) : null}
            <div className="mt-4 whitespace-pre-wrap text-sm leading-7 text-white/90">
              {summary.summary}
            </div>
          </article>
        ) : (
          !loadingSummary && (
            <p className="text-sm text-white/50">
              Choose a topic and click Generate summary to build notes for this section.
            </p>
          )
        )}
      </div>
    </main>
  );
}
