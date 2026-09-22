import { useEffect, useState } from "react";
import StructurePanel from "../components/StructurePanel.jsx";
import { fetchStatistics } from "../api.js";

export default function StatisticsPane({ docId, docName, onStructureChange }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!docId) {
      setData(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    setError("");
    fetchStatistics(docId)
      .then((payload) => {
        if (!cancelled) setData(payload);
      })
      .catch((exc) => {
        if (!cancelled) setError(exc.message);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [docId]);

  if (!docId) {
    return (
      <main className="flex min-w-0 flex-1 items-center justify-center bg-navy px-8">
        <p className="text-center text-sm text-gold">
          Pick a PDF on the left to see its statistics.
        </p>
      </main>
    );
  }

  const structure = data?.structure || {};
  const lastQuiz = data?.last_quiz;

  return (
    <main className="flex min-h-0 min-w-0 flex-1 flex-col bg-navy">
      <header className="border-b border-white/10 px-5 py-4">
        <p className="text-xs text-gold">{docName || data?.filename || "Document"}</p>
        <h2 className="mt-1 text-lg font-semibold text-gold">Statistics</h2>
      </header>
      <div className="min-h-0 flex-1 overflow-y-auto px-5 py-4 text-sm text-white/90">
        {error ? <p className="text-rose-400">{error}</p> : null}
        {loading ? <p className="text-gold/80">Loading…</p> : null}
        {data ? (
          <>
            <div className="flex flex-wrap gap-3">
              <span className="rounded-full bg-navy-panel px-3 py-1">
                Topics {data.topics?.length ?? 0}
              </span>
              <span className="rounded-full bg-navy-panel px-3 py-1">
                Pipeline {structure.pipeline || "—"}
              </span>
              <span className="rounded-full bg-navy-panel px-3 py-1">
                Status {structure.status || "—"}
              </span>
              <span className="rounded-full bg-navy-panel px-3 py-1">
                Version {structure.active_version ?? "—"}
              </span>
            </div>
            {structure.source_document ? (
              <p className="mt-3 text-xs text-white/50">{structure.source_document}</p>
            ) : null}

            <div className="mt-6">
              <StructurePanel
                docId={docId}
                allowReprocess
                onStructureChange={onStructureChange}
              />
            </div>

            <h3 className="mt-6 text-sm font-semibold text-gold">Topics</h3>
            {data.topics?.length ? (
              <ul className="mt-2 list-disc space-y-1 pl-5">
                {data.topics.map((topic) => (
                  <li key={topic}>{topic}</li>
                ))}
              </ul>
            ) : (
              <p className="mt-2 text-gold/80">No topics in this document.</p>
            )}

            <h3 className="mt-6 text-sm font-semibold text-gold">Latest quiz (this session)</h3>
            {lastQuiz ? (
              <p className="mt-2">
                Score {lastQuiz.score} / {lastQuiz.total} ({lastQuiz.percentage}%)
              </p>
            ) : (
              <p className="mt-2 text-gold/80">
                No quiz graded yet in this API session. Take a quiz to see a score here.
              </p>
            )}
          </>
        ) : null}
      </div>
    </main>
  );
}
