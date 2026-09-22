import { useEffect, useState } from "react";
import { fetchStudy, generateQuiz, gradeQuiz } from "../api.js";

const DIFFICULTIES = ["Easy", "Medium", "Hard"];
const COUNTS = [5, 10, 15, 20];

export default function QuizPane({ docId, docName }) {
  const [topics, setTopics] = useState([]);
  const [topic, setTopic] = useState("");
  const [difficulty, setDifficulty] = useState("Medium");
  const [questions, setQuestions] = useState(5);
  const [quiz, setQuiz] = useState(null);
  const [answers, setAnswers] = useState([]);
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!docId) {
      setTopics([]);
      setTopic("");
      setQuiz(null);
      setResult(null);
      return;
    }
    let cancelled = false;
    setError("");
    fetchStudy(docId)
      .then((data) => {
        if (cancelled) return;
        const list = data.topics || [];
        setTopics(list);
        setTopic(list[0] || "");
      })
      .catch((exc) => {
        if (!cancelled) setError(exc.message);
      });
    return () => {
      cancelled = true;
    };
  }, [docId]);

  async function onGenerate(event) {
    event.preventDefault();
    if (!docId || !topic || busy) return;
    setBusy(true);
    setError("");
    setResult(null);
    setQuiz(null);
    try {
      const next = await generateQuiz(docId, {
        topic,
        questions: Number(questions),
        difficulty,
      });
      setQuiz(next);
      setAnswers(Array((next.questions || []).length).fill(null));
    } catch (exc) {
      setError(exc.message);
      setQuiz(null);
    } finally {
      setBusy(false);
    }
  }

  async function onSubmit(event) {
    event.preventDefault();
    if (!quiz || busy) return;
    if (answers.some((item) => item === null)) {
      setError("Answer every question before submitting.");
      return;
    }
    setBusy(true);
    setError("");
    try {
      setResult(await gradeQuiz(quiz.quiz_id, answers));
    } catch (exc) {
      setError(exc.message);
    } finally {
      setBusy(false);
    }
  }

  if (!docId) {
    return (
      <main className="flex min-w-0 flex-1 items-center justify-center bg-navy px-8">
        <p className="text-center text-sm text-gold">
          Pick a PDF on the left to generate a quiz.
        </p>
      </main>
    );
  }

  return (
    <main className="flex min-h-0 min-w-0 flex-1 flex-col bg-navy">
      <form
        className="flex flex-wrap items-end gap-3 border-b border-white/10 px-5 py-4"
        onSubmit={onGenerate}
      >
        <p className="w-full text-xs text-gold">{docName || "Document"}</p>
        <label className="text-xs text-gold">
          Topic
          <select
            className="mt-1 block min-w-48 rounded-lg border border-white/15 bg-navy-deep px-3 py-2 text-sm text-white"
            value={topic}
            disabled={busy || !topics.length}
            onChange={(event) => setTopic(event.target.value)}
          >
            {topics.map((item) => (
              <option key={item} value={item}>
                {item}
              </option>
            ))}
          </select>
        </label>
        <label className="text-xs text-gold">
          Difficulty
          <select
            className="mt-1 block rounded-lg border border-white/15 bg-navy-deep px-3 py-2 text-sm text-white"
            value={difficulty}
            disabled={busy}
            onChange={(event) => setDifficulty(event.target.value)}
          >
            {DIFFICULTIES.map((item) => (
              <option key={item} value={item}>
                {item}
              </option>
            ))}
          </select>
        </label>
        <label className="text-xs text-gold">
          Questions
          <select
            className="mt-1 block rounded-lg border border-white/15 bg-navy-deep px-3 py-2 text-sm text-white"
            value={questions}
            disabled={busy}
            onChange={(event) => setQuestions(Number(event.target.value))}
          >
            {COUNTS.map((item) => (
              <option key={item} value={item}>
                {item}
              </option>
            ))}
          </select>
        </label>
        <button
          type="submit"
          className="rounded-full bg-cyan-pill px-4 py-2 text-sm font-medium text-navy-deep disabled:opacity-40"
          disabled={busy || !topic}
        >
          {busy && !quiz ? "Generating…" : "Generate quiz"}
        </button>
      </form>

      <div className="min-h-0 flex-1 overflow-y-auto px-5 py-4">
        {error ? <p className="mb-3 text-sm text-rose-400">{error}</p> : null}
        {busy && !quiz ? (
          <p className="text-sm text-gold/80">Generating quiz… this can take a while.</p>
        ) : null}
        {quiz && !result ? (
          <form onSubmit={onSubmit}>
            {(quiz.questions || []).map((question, index) => (
              <fieldset key={index} className="mb-6">
                <legend className="text-sm font-semibold text-gold">
                  Question {index + 1}
                </legend>
                <p className="mt-2 text-sm text-white/90">{question.question}</p>
                <div className="mt-3 space-y-2">
                  {(question.options || []).map((option, optionIndex) => (
                    <label
                      key={optionIndex}
                      className="flex cursor-pointer items-start gap-2 text-sm text-white/85"
                    >
                      <input
                        type="radio"
                        name={`q-${index}`}
                        checked={answers[index] === optionIndex}
                        disabled={busy}
                        onChange={() => {
                          const next = [...answers];
                          next[index] = optionIndex;
                          setAnswers(next);
                        }}
                      />
                      {option}
                    </label>
                  ))}
                </div>
              </fieldset>
            ))}
            <button
              type="submit"
              className="rounded-full bg-cyan-pill px-4 py-2 text-sm font-medium text-navy-deep disabled:opacity-40"
              disabled={busy}
            >
              Submit quiz
            </button>
          </form>
        ) : null}
        {result ? (
          <div>
            <h2 className="text-lg font-semibold text-gold">Results</h2>
            <p className="mt-2 text-sm text-white/90">
              Score: {result.score} / {result.total} ({result.percentage}%)
            </p>
            {(result.results || []).map((item, index) => (
              <div
                key={index}
                className="mt-4 rounded-xl border border-white/10 bg-navy-panel p-4 text-sm"
              >
                <p className="font-semibold text-gold">Question {index + 1}</p>
                <p className="mt-2 text-white/90">{item.question}</p>
                <p className="mt-2 text-white/80">
                  Your answer: {item.options?.[item.user_answer] ?? "—"}
                </p>
                <p className="text-white/80">
                  Correct answer: {item.options?.[item.correct_answer] ?? "—"}
                </p>
                <p className="mt-2 text-white/70">{item.explanation}</p>
              </div>
            ))}
            <button
              type="button"
              className="mt-4 rounded-full border border-gold/40 px-4 py-2 text-sm text-gold"
              onClick={() => {
                setQuiz(null);
                setResult(null);
                setAnswers([]);
              }}
            >
              New quiz
            </button>
          </div>
        ) : null}
      </div>
    </main>
  );
}
