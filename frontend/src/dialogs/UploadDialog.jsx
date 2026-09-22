import { useEffect, useRef, useState } from "react";
import { PIPELINE_OPTIONS } from "../components/PipelineRunReport.jsx";
import OutlineCategoryControls from "../components/OutlineCategoryControls.jsx";
import PipelineRunReport from "../components/PipelineRunReport.jsx";
import StructurePanel from "../components/StructurePanel.jsx";
import { processUpload, stageUpload } from "../api.js";

export default function UploadDialog({
  open,
  onClose,
  onComplete,
  categories,
  defaultCategoryId,
}) {
  const [mode, setMode] = useState("independent");
  const [categoryId, setCategoryId] = useState(defaultCategoryId || "");
  const [step, setStep] = useState("file");
  const [pipeline, setPipeline] = useState("A");
  const [outlineCategoryMode, setOutlineCategoryMode] = useState("auto");
  const [outlineCategoryHint, setOutlineCategoryHint] = useState("");
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState("");
  const [error, setError] = useState("");
  const [fileName, setFileName] = useState("");
  const [selectedFile, setSelectedFile] = useState(null);
  const [result, setResult] = useState(null);
  const fileRef = useRef(null);

  useEffect(() => {
    if (!open) return;
    setCategoryId(defaultCategoryId || "");
    setStep("file");
    setPipeline("A");
    setOutlineCategoryMode("auto");
    setOutlineCategoryHint("");
    setError("");
    setStatus("");
    setFileName("");
    setSelectedFile(null);
    setResult(null);
    if (fileRef.current) fileRef.current.value = "";
  }, [open, defaultCategoryId]);

  function setChosenFile(file) {
    if (!file) {
      setSelectedFile(null);
      setFileName("");
      return;
    }
    setSelectedFile(file);
    setFileName(file.name);
  }

  if (!open) return null;

  const resolvedCategoryId = mode === "subcategory" ? categoryId : undefined;

  function goToPipeline(event) {
    event?.preventDefault();
    const file = selectedFile || fileRef.current?.files?.[0];
    if (!file || busy) return;
    if (mode === "subcategory" && !categoryId) {
      setError("Pick a category for a subcategory upload.");
      return;
    }
    setSelectedFile(file);
    setError("");
    setStep("pipeline");
  }

  async function runProcess(selectedPipeline) {
    const file = selectedFile || fileRef.current?.files?.[0];
    if (!file) {
      setError("PDF file was lost. Go back and choose the file again.");
      return;
    }
    setBusy(true);
    setError("");
    setStatus("Staging PDF…");
    try {
      const staged = await stageUpload(file, resolvedCategoryId);
      setStatus(`Processing via Pipeline ${selectedPipeline}… this can take a while.`);
      const processed = await processUpload(
        staged.upload_id,
        selectedPipeline,
        resolvedCategoryId || staged.category_id,
        {
          outlineCategoryMode: outlineCategoryMode,
          outlineCategoryHint: outlineCategoryHint,
        },
      );
      setResult(processed);
      if (processed.structure?.validation_required) {
        setStep("validation");
      } else {
        setStep("report");
      }
      setStatus("");
    } catch (exc) {
      setError(exc.message);
      setStatus("");
    } finally {
      setBusy(false);
    }
  }

  function submitPipeline(event) {
    event?.preventDefault();
    if (busy) return;
    void runProcess(pipeline);
  }

  function finish() {
    if (result) onComplete?.(result);
    onClose();
  }

  return (
    <div className="fixed inset-0 z-20 flex items-center justify-center bg-black/60 p-4">
      <div className="flex max-h-[90vh] w-full max-w-2xl flex-col overflow-hidden rounded-2xl border border-gold/40 bg-navy-panel shadow-xl">
        <div className="border-b border-white/10 px-5 py-4">
          <h2 className="text-sm font-semibold tracking-wide text-gold">Create new upload</h2>
          {step === "pipeline" ? (
            <p className="mt-1 text-xs text-white/60">
              Choose how structured this document is. Processing starts after you select a pipeline.
            </p>
          ) : null}
        </div>

        <div className="min-h-0 flex-1 overflow-y-auto px-5 py-4">
          {step === "file" ? (
            <form onSubmit={goToPipeline}>
              <fieldset className="space-y-2 text-sm text-white/90" disabled={busy}>
                <label className="flex items-center gap-2">
                  <input
                    type="radio"
                    name="upload-mode"
                    checked={mode === "independent"}
                    onChange={() => setMode("independent")}
                  />
                  Independent (Default category)
                </label>
                <label className="flex items-center gap-2">
                  <input
                    type="radio"
                    name="upload-mode"
                    checked={mode === "subcategory"}
                    onChange={() => setMode("subcategory")}
                  />
                  Subcategory (into an existing category)
                </label>
              </fieldset>

              {mode === "subcategory" ? (
                <select
                  className="mt-3 w-full rounded-lg border border-white/15 bg-navy-deep px-3 py-2 text-sm text-white outline-none focus:border-cyan-pill"
                  value={categoryId}
                  disabled={busy}
                  onChange={(event) => setCategoryId(event.target.value)}
                >
                  <option value="">Select a category</option>
                  {categories.map((category) => (
                    <option key={category.category_id} value={category.category_id}>
                      {category.name}
                    </option>
                  ))}
                </select>
              ) : null}

              <label
                className="mt-4 flex cursor-pointer flex-col items-center rounded-xl border border-dashed border-gold/40 px-4 py-6 text-center text-sm text-gold/90"
                onDragOver={(event) => event.preventDefault()}
                onDrop={(event) => {
                  event.preventDefault();
                  const dropped = event.dataTransfer.files?.[0];
                  if (!dropped || busy || fileRef.current == null) return;
                  const transfer = new DataTransfer();
                  transfer.items.add(dropped);
                  fileRef.current.files = transfer.files;
                  setChosenFile(dropped);
                }}
              >
                <input
                  ref={fileRef}
                  type="file"
                  accept="application/pdf"
                  className="hidden"
                  disabled={busy}
                  onChange={(event) => setChosenFile(event.target.files?.[0] || null)}
                />
                {fileName || "Drop a PDF or click to choose"}
              </label>
            </form>
          ) : null}

          {step === "pipeline" ? (
            <form id="upload-pipeline-form" onSubmit={submitPipeline}>
              <div className="grid gap-3 sm:grid-cols-3">
                {PIPELINE_OPTIONS.map((option) => (
                  <button
                    key={option.code}
                    type="button"
                    className={`rounded-xl border px-3 py-4 text-left transition ${
                      pipeline === option.code
                        ? "border-cyan-pill bg-cyan-pill/10"
                        : "border-white/15 bg-navy-deep hover:border-gold/40"
                    }`}
                    disabled={busy}
                    onClick={() => setPipeline(option.code)}
                  >
                    <p className="text-sm font-medium text-gold">{option.label}</p>
                    <p className="mt-1 text-xs text-white/60">{option.hint}</p>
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
            </form>
          ) : null}

          {step === "report" && result ? (
            <PipelineRunReport
              report={result.run_report}
              structure={result.structure}
              fellBack={result.fell_back}
              requestedPipeline={result.requested_pipeline}
              usedPipeline={result.used_pipeline}
              onReprocess={() => setStep("pipeline")}
              reprocessBusy={busy}
            />
          ) : null}

          {step === "validation" && result?.doc_id ? (
            <StructurePanel
              docId={result.doc_id}
              runReport={result.run_report}
              onReprocess={() => setStep("pipeline")}
              reprocessBusy={busy}
              onStructureChange={(structure) => {
                setResult((prev) => (prev ? { ...prev, structure } : prev));
              }}
            />
          ) : null}

          {status ? <p className="mt-3 text-xs text-gold/80">{status}</p> : null}
          {error ? <p className="mt-3 text-xs text-rose-400">{error}</p> : null}
        </div>

        <div className="flex justify-end gap-2 border-t border-white/10 px-5 py-4">
          <button
            type="button"
            className="rounded-full px-4 py-1.5 text-sm text-gold hover:text-white disabled:opacity-40"
            onClick={onClose}
            disabled={busy}
          >
            Cancel
          </button>

          {step === "file" ? (
            <button
              type="button"
              className="rounded-full bg-cyan-pill px-4 py-1.5 text-sm font-medium text-navy-deep disabled:opacity-40"
              disabled={busy || !fileName || (mode === "subcategory" && !categoryId)}
              onClick={goToPipeline}
            >
              Next: choose pipeline
            </button>
          ) : null}

          {step === "pipeline" ? (
            <>
              <button
                type="button"
                className="rounded-full px-4 py-1.5 text-sm text-gold hover:text-white disabled:opacity-40"
                disabled={busy}
                onClick={() => setStep("file")}
              >
                Back
              </button>
              <button
                type="submit"
                form="upload-pipeline-form"
                className="rounded-full bg-cyan-pill px-4 py-1.5 text-sm font-medium text-navy-deep disabled:opacity-40"
                disabled={busy || !selectedFile}
              >
                {busy ? "Processing…" : `Run Pipeline ${pipeline}`}
              </button>
            </>
          ) : null}

          {step === "report" || step === "validation" ? (
            <button
              type="button"
              className="rounded-full bg-cyan-pill px-4 py-1.5 text-sm font-medium text-navy-deep"
              onClick={finish}
            >
              Done
            </button>
          ) : null}
        </div>
      </div>
    </div>
  );
}
