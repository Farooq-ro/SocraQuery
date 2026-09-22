import { useEffect, useState } from "react";
import { fetchStudy, fetchStudyMaterial, fetchTopicSummary } from "../api.js";

export default function StudyPane({ docId, docName }) {
  const [topics, setTopics] = useState([]);
  const [recommended, setRecommended] = useState(null);
  const [topic, setTopic] = useState("");
  const [material, setMaterial] = useState(null);
  const [tab, setTab] = useState("full");
  const [topicSummary, setTopicSummary] = useState(null);
  const [summaryLoading, setSummaryLoading] = useState(false);
  const [subtopic, setSubtopic] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!docId) {
      setTopics([]);
      setRecommended(null);
      setTopic("");
      setMaterial(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    setError("");
    fetchStudy(docId)
      .then((data) => {
        if (cancelled) return;
        const list = data.topics || [];
        setTopics(list);
        setRecommended(data.recommended || null);
        const rec = data.recommended?.topic;
        setTopic(rec && list.includes(rec) ? rec : list[0] || "");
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

  useEffect(() => {
    if (!docId || !topic) {
      setMaterial(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    setError("");
    fetchStudyMaterial(docId, topic)
      .then((data) => {
        if (cancelled) return;
        setMaterial(data);
        const first = (data.subtopics || [])[0]?.title || "";
        setSubtopic(first);
        setTab("full");
        setTopicSummary(null);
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
  }, [docId, topic]);

  useEffect(() => {
    setTopicSummary(null);
  }, [topic]);

  async function loadSummary() {
    if (!docId || !topic) return;
    setSummaryLoading(true);
    setError("");
    try {
      const payload = await fetchTopicSummary(docId, topic);
      setTopicSummary(payload);
      setTab("summary");
    } catch (exc) {
      setError(exc.message);
    } finally {
      setSummaryLoading(false);
    }
  }

  if (!docId) {
    return (
      <main className="flex min-w-0 flex-1 items-center justify-center bg-navy px-8">
        <p className="text-center text-sm text-gold">
          Pick a PDF on the left to study. Study is per document.
        </p>
      </main>
    );
  }

  const card = material?.card;
  const activeSub = (material?.subtopics || []).find((item) => item.title === subtopic);

  return (
    <main className="flex min-h-0 min-w-0 flex-1 flex-col bg-navy">
      <header className="border-b border-white/10 px-5 py-4">
        <p className="text-xs text-gold">{docName || "Document"}</p>
        {recommended?.topic ? (
          <p className="mt-2 text-xs leading-5 text-gold/80">
            Recommended start: {recommended.topic}
            {recommended.prerequisites?.length
              ? ` · Prerequisites: ${recommended.prerequisites.join(", ")}`
              : ""}
          </p>
        ) : null}
        <label className="mt-3 block text-xs text-gold">
          Topic
          <select
            className="mt-1 w-full max-w-md rounded-lg border border-white/15 bg-navy-deep px-3 py-2 text-sm text-white"
            value={topic}
            disabled={loading || !topics.length}
            onChange={(event) => setTopic(event.target.value)}
          >
            {topics.map((item) => (
              <option key={item} value={item}>
                {item}
              </option>
            ))}
          </select>
        </label>
      </header>

      <div className="min-h-0 flex-1 overflow-y-auto px-5 py-4">
        {error ? <p className="text-sm text-rose-400">{error}</p> : null}
        {loading && !card ? <p className="text-sm text-gold/80">Loading study material…</p> : null}
        {!loading && topics.length === 0 ? (
          <p className="text-sm text-gold">No topics available for this PDF.</p>
        ) : null}
        {card ? (
          <>
            <h2 className="text-xl font-semibold text-gold">{card.topic}</h2>
            <div className="mt-3 flex flex-wrap gap-3 text-sm">
              <span className="rounded-full bg-navy-panel px-3 py-1 text-white/90">
                Importance {card.importance ?? "—"}
              </span>
              <span className="rounded-full bg-navy-panel px-3 py-1 text-white/90">
                Difficulty {card.difficulty ?? "—"}
              </span>
              <span className="rounded-full bg-navy-panel px-3 py-1 text-white/90">
                Study time {card.study_time ?? "—"} min
              </span>
            </div>
            {material.pages ? (
              <p className="mt-3 text-sm text-white/80">{material.pages}</p>
            ) : null}
            {card.cluster ? (
              <p className="mt-1 text-sm text-white/80">Cluster: {card.cluster}</p>
            ) : null}
            {card.prerequisites?.length ? (
              <p className="mt-1 text-sm text-white/80">
                Prerequisites: {card.prerequisites.join(", ")}
              </p>
            ) : null}

            <div className="mt-5 flex flex-wrap gap-2">
              <button
                type="button"
                className={`rounded-full px-4 py-1.5 text-sm ${
                  tab === "full" ? "bg-white text-navy-deep" : "bg-cyan-pill text-navy-deep"
                }`}
                onClick={() => setTab("full")}
              >
                Full topic
              </button>
              <button
                type="button"
                className={`rounded-full px-4 py-1.5 text-sm ${
                  tab === "sub" ? "bg-white text-navy-deep" : "bg-cyan-pill text-navy-deep"
                }`}
                onClick={() => setTab("sub")}
              >
                Subtopic deep-dive
              </button>
              <button
                type="button"
                className={`rounded-full px-4 py-1.5 text-sm ${
                  tab === "summary" ? "bg-white text-navy-deep" : "bg-cyan-pill text-navy-deep"
                }`}
                disabled={summaryLoading}
                onClick={() => {
                  if (topicSummary) setTab("summary");
                  else void loadSummary();
                }}
              >
                {summaryLoading ? "Summary…" : "Summary"}
              </button>
            </div>

            {tab === "summary" ? (
              <div className="mt-4">
                {topicSummary ? (
                  <div className="whitespace-pre-wrap text-sm leading-6 text-white/90">
                    {topicSummary.summary}
                  </div>
                ) : (
                  <button
                    type="button"
                    className="rounded-full bg-cyan-pill px-4 py-1.5 text-sm text-navy-deep disabled:opacity-40"
                    disabled={summaryLoading}
                    onClick={loadSummary}
                  >
                    Generate summary
                  </button>
                )}
              </div>
            ) : null}

            {tab === "full" ? (
              <div className="mt-4 whitespace-pre-wrap text-sm leading-6 text-white/90">
                {material.full_content || "No notes available for this topic."}
              </div>
            ) : (
              <div className="mt-4">
                {(material.subtopics || []).length === 0 ? (
                  <p className="text-sm text-gold/80">No subtopics available for deep-dive.</p>
                ) : (
                  <>
                    <div className="flex flex-wrap gap-2">
                      {material.subtopics.map((item) => (
                        <button
                          key={item.title}
                          type="button"
                          className={`rounded-full px-3 py-1 text-xs ${
                            subtopic === item.title
                              ? "bg-white text-navy-deep"
                              : "bg-cyan-pill text-navy-deep"
                          }`}
                          onClick={() => setSubtopic(item.title)}
                        >
                          {item.title}
                        </button>
                      ))}
                    </div>
                    {activeSub ? (
                      <div className="mt-4 rounded-xl border border-white/10 bg-navy-panel p-4">
                        <h3 className="text-sm font-semibold text-gold">{activeSub.title}</h3>
                        {activeSub.pages ? (
                          <p className="mt-1 text-xs text-white/60">{activeSub.pages}</p>
                        ) : null}
                        <p className="mt-3 whitespace-pre-wrap text-sm leading-6 text-white/90">
                          {activeSub.content || "No content available for this subtopic."}
                        </p>
                      </div>
                    ) : null}
                  </>
                )}
              </div>
            )}
          </>
        ) : null}
      </div>
    </main>
  );
}
