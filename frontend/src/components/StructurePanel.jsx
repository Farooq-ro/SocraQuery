import { useCallback, useEffect, useState } from "react";
import {
  acceptStructure,
  fetchDocumentStructure,
  pollStructureRebuild,
  rebuildStructure,
  reprocessDocument,
} from "../api.js";
import OutlineCategoryControls from "./OutlineCategoryControls.jsx";
import PipelineRunReport, { PIPELINE_OPTIONS } from "./PipelineRunReport.jsx";

export default function StructurePanel({
  docId,
  compact = false,
  onStructureChange,
  runReport = null,
  onReprocess,
  reprocessBusy = false,
  allowReprocess = false,
}) {
  const [structure, setStructure] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [showReprocess, setShowReprocess] = useState(false);
  const [reprocessPipeline, setReprocessPipeline] = useState("A");
  const [outlineCategoryMode, setOutlineCategoryMode] = useState("auto");
  const [outlineCategoryHint, setOutlineCategoryHint] = useState("");
  const [latestReport, setLatestReport] = useState(runReport);

  useEffect(() => {
    setLatestReport(runReport);
  }, [runReport]);

  const loadStructure = useCallback(async () => {
    if (!docId) {
      setStructure(null);
      return;
    }
    try {
      setError("");
      const payload = await fetchDocumentStructure(docId);
      setStructure(payload);
      onStructureChange?.(payload);
    } catch (exc) {
      setError(exc.message);
      setStructure(null);
    }
  }, [docId, onStructureChange]);

  useEffect(() => {
    loadStructure();
  }, [loadStructure]);

  useEffect(() => {
    if (!docId || structure?.status !== "rebuilding") return undefined;
    const timer = window.setInterval(async () => {
      try {
        const payload = await pollStructureRebuild(docId);
        setStructure(payload);
        onStructureChange?.(payload);
        if (payload.status !== "rebuilding") {
          await loadStructure();
        }
      } catch {
        // keep polling until resolved or user leaves
      }
    }, 3000);
    return () => window.clearInterval(timer);
  }, [docId, structure?.status, loadStructure, onStructureChange]);

  async function onRunReprocess() {
    if (!docId) return;
    setBusy(true);
    setError("");
    try {
      const payload = await reprocessDocument(docId, reprocessPipeline, {
        outlineCategoryMode,
        outlineCategoryHint,
      });
      setLatestReport(payload.run_report);
      setStructure(payload.structure);
      onStructureChange?.(payload.structure);
      setShowReprocess(false);
      onReprocess?.(payload);
    } catch (exc) {
      setError(exc.message);
    } finally {
      setBusy(false);
    }
  }

  if (!docId) return null;

  async function onAccept() {
    setBusy(true);
    setError("");
    try {
      const payload = await acceptStructure(docId);
      setStructure(payload);
      onStructureChange?.(payload);
    } catch (exc) {
      setError(exc.message);
    } finally {
      setBusy(false);
    }
  }

  async function onRebuild() {
    setBusy(true);
    setError("");
    try {
      const payload = await rebuildStructure(docId);
      setStructure(payload);
      onStructureChange?.(payload);
    } catch (exc) {
      setError(exc.message);
    } finally {
      setBusy(false);
    }
  }

  if (!structure && !error) {
    return compact ? null : <p className="text-xs text-gold/80">Loading structure…</p>;
  }

  const validationRequired = structure?.validation_required;

  return (
    <div className={`rounded-xl border border-white/10 bg-navy-panel ${compact ? "p-3" : "p-4"}`}>
      <div className="flex flex-wrap items-center gap-2 text-xs">
        <span className="rounded-full bg-navy-deep px-2 py-1 text-gold">
          Pipeline {structure?.pipeline || "—"}
        </span>
        <span className="rounded-full bg-navy-deep px-2 py-1 text-white/80">
          Status {structure?.status || "—"}
        </span>
        {structure?.active_version != null ? (
          <span className="rounded-full bg-navy-deep px-2 py-1 text-white/80">
            v{structure.active_version}
          </span>
        ) : null}
      </div>

      {structure?.status === "rebuilding" ? (
        <p className="mt-2 text-xs text-gold/80">
          Rebuilding with AI{structure.rebuild_stage ? `: ${structure.rebuild_stage}` : "…"}
        </p>
      ) : null}

      {structure?.rebuild_error ? (
        <p className="mt-2 text-xs text-rose-400">Last rebuild failed: {structure.rebuild_error}</p>
      ) : null}

      {validationRequired ? (
        <div className="mt-3 space-y-3">
          <p className="text-xs leading-5 text-gold/90">
            Pipeline A detected a reliable heading structure. Review the hierarchy, then continue
            or rebuild with AI.
          </p>
          <PipelineRunReport report={runReport} structure={structure} />
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              className="rounded-full bg-cyan-pill px-4 py-1.5 text-sm font-medium text-navy-deep disabled:opacity-40"
              disabled={busy}
              onClick={onAccept}
            >
              Continue with this structure
            </button>
            <button
              type="button"
              className="rounded-full border border-gold/40 px-4 py-1.5 text-sm text-gold disabled:opacity-40"
              disabled={busy || structure?.is_rebuilding}
              onClick={onRebuild}
            >
              Rebuild structure with AI
            </button>
          </div>
        </div>
      ) : (
        <div className="mt-3">
          <button
            type="button"
            className="rounded-full border border-gold/40 px-4 py-1.5 text-sm text-gold disabled:opacity-40"
            disabled={busy || structure?.is_rebuilding}
            onClick={onRebuild}
          >
            Rebuild structure with AI
          </button>
        </div>
      )}

      {!compact && latestReport ? (
        <div className="mt-4 border-t border-white/10 pt-4">
          <h4 className="text-xs font-semibold uppercase tracking-wide text-gold">
            Pipeline run report
          </h4>
          <div className="mt-3">
            <PipelineRunReport
              report={latestReport}
              structure={structure}
              onReprocess={
                allowReprocess || onReprocess
                  ? () => setShowReprocess((value) => !value)
                  : undefined
              }
              reprocessBusy={busy || reprocessBusy}
            />
          </div>
        </div>
      ) : null}

      {showReprocess ? (
        <div className="mt-4 space-y-3 rounded-lg border border-white/10 bg-navy-deep p-3">
          <p className="text-xs text-gold">Pick a pipeline to reprocess this PDF.</p>
          <div className="grid gap-2 sm:grid-cols-3">
            {PIPELINE_OPTIONS.map((option) => (
              <button
                key={option.code}
                type="button"
                className={`rounded-lg border px-2 py-2 text-left text-xs ${
                  reprocessPipeline === option.code
                    ? "border-cyan-pill text-gold"
                    : "border-white/15 text-white/70"
                }`}
                onClick={() => setReprocessPipeline(option.code)}
              >
                {option.label}
              </button>
            ))}
          </div>
          <OutlineCategoryControls
            mode={outlineCategoryMode}
            onModeChange={setOutlineCategoryMode}
            hint={outlineCategoryHint}
            onHintChange={setOutlineCategoryHint}
            disabled={busy}
          />
          <button
            type="button"
            className="rounded-full bg-cyan-pill px-4 py-1.5 text-sm font-medium text-navy-deep disabled:opacity-40"
            disabled={busy}
            onClick={onRunReprocess}
          >
            {busy ? "Reprocessing…" : `Run Pipeline ${reprocessPipeline}`}
          </button>
        </div>
      ) : null}

      {allowReprocess && !latestReport && !compact ? (
        <button
          type="button"
          className="mt-3 rounded-full border border-gold/40 px-4 py-1.5 text-sm text-gold disabled:opacity-40"
          disabled={busy}
          onClick={() => setShowReprocess((value) => !value)}
        >
          Test with different pipeline
        </button>
      ) : null}

      {error ? <p className="mt-2 text-xs text-rose-400">{error}</p> : null}
    </div>
  );
}
