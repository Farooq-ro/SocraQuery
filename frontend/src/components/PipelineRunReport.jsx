export const PIPELINE_OPTIONS = [
  { code: "A", label: "Very Well Structured", hint: "Pipeline A — outline + Python draft" },
  { code: "B", label: "Moderately Structured", hint: "Pipeline B — snippet-guided LLM" },
  { code: "C", label: "Unstructured / Raw", hint: "Pipeline C — embed / content inference" },
];

function groupHierarchyForDisplay(hierarchy) {
  if (!hierarchy?.length) return [];
  if (hierarchy[0]?.topics) {
    return hierarchy.map((group, index) => ({
      key: group.category || `group-${index}`,
      category: group.category,
      topics: group.topics || [],
    }));
  }
  const hasCategory = hierarchy.some((item) => item.category);
  if (!hasCategory) return [{ key: "flat", category: null, topics: hierarchy }];

  const groups = [];
  let currentCategory = undefined;
  let bucket = [];
  for (const item of hierarchy) {
    const cat = item.category || null;
    if (cat !== currentCategory) {
      if (bucket.length) {
        groups.push({ key: currentCategory || `g-${groups.length}`, category: currentCategory, topics: bucket });
      }
      currentCategory = cat;
      bucket = [];
    }
    bucket.push(item);
  }
  if (bucket.length) {
    groups.push({ key: currentCategory || `g-${groups.length}`, category: currentCategory, topics: bucket });
  }
  return groups;
}

function TopicRow({ item }) {
  return (
    <li className="rounded-lg bg-navy-deep/80 px-3 py-2">
      <p className="font-medium text-gold">{item.topic || "Untitled"}</p>
      {item.subtopics?.length ? (
        <ul className="mt-1 list-disc space-y-0.5 pl-4 text-xs text-white/70">
          {item.subtopics.map((subtopic) => (
            <li key={subtopic}>{subtopic}</li>
          ))}
        </ul>
      ) : (
        <p className="mt-1 text-xs text-white/40">No subtopics</p>
      )}
    </li>
  );
}

function HierarchyPreview({ hierarchy }) {
  const groups = groupHierarchyForDisplay(hierarchy);
  if (!groups.length) {
    return <p className="text-xs text-white/50">No hierarchy topics available.</p>;
  }
  const showHeaders = groups.some((group) => group.category);
  return (
    <ul className="space-y-3 text-sm text-white/90">
      {groups.map((group) => (
        <li key={group.key}>
          {showHeaders && group.category ? (
            <p className="mb-1 text-xs font-semibold uppercase tracking-wide text-cyan-pill/90">
              {group.category}
            </p>
          ) : null}
          <ul className="space-y-2">
            {(group.topics || []).map((item) => (
              <TopicRow key={item.topic || "untitled"} item={item} />
            ))}
          </ul>
        </li>
      ))}
    </ul>
  );
}

export default function PipelineRunReport({
  report,
  structure,
  fellBack,
  requestedPipeline,
  usedPipeline,
  onReprocess,
  reprocessBusy = false,
}) {
  if (!report) return null;

  const hierarchy = structure?.hierarchy || [];

  return (
    <div className="space-y-4 text-sm text-white/90">
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        <Metric label="Requested" value={report.requested_pipeline || requestedPipeline} />
        <Metric label="Used" value={report.used_pipeline || usedPipeline} />
        <Metric label="Elapsed (ms)" value={report.elapsed_ms} />
        <Metric label="Headings" value={report.heading_count} />
      </div>

      <p className="text-xs text-white/50">
        Auto-detected reference pipeline: {report.auto_selected_pipeline || "—"} | Fell back:{" "}
        {String(report.fell_back ?? fellBack ?? false)}
      </p>

      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        <Metric label="LLM calls" value={report.generation_calls} />
        <Metric label="Embed calls" value={report.embedding_calls} />
        <Metric label="Eval tokens" value={report.eval_tokens} />
        <Metric label="Prompt tokens" value={report.prompt_tokens} />
      </div>

      <p className="text-xs text-white/70">
        Topics: {report.topic_count ?? "—"} | Subsections: {report.subsection_count ?? "—"}
      </p>

      {report.execution_profile && Object.keys(report.execution_profile).length > 0 ? (
        <details className="rounded-lg border border-white/10 bg-navy-deep px-3 py-2">
          <summary className="cursor-pointer text-xs text-gold">Execution profile</summary>
          <pre className="mt-2 overflow-x-auto text-xs text-white/70">
            {JSON.stringify(report.execution_profile, null, 2)}
          </pre>
        </details>
      ) : null}

      {report.validation ? (
        <details className="rounded-lg border border-white/10 bg-navy-deep px-3 py-2">
          <summary className="cursor-pointer text-xs text-gold">Validation</summary>
          <div className="mt-2 space-y-1 text-xs text-white/70">
            <p>Hierarchy valid: {report.validation?.hierarchy?.valid}</p>
            <p>Coverage valid: {report.validation?.coverage?.valid}</p>
          </div>
        </details>
      ) : null}

      <div>
        <h4 className="text-xs font-semibold uppercase tracking-wide text-gold">Hierarchy preview</h4>
        <div className="mt-2">
          <HierarchyPreview hierarchy={hierarchy} />
        </div>
      </div>

      {onReprocess ? (
        <button
          type="button"
          className="w-full rounded-full border border-gold/40 px-4 py-2 text-sm text-gold hover:bg-white/5 disabled:opacity-40"
          disabled={reprocessBusy}
          onClick={onReprocess}
        >
          {reprocessBusy ? "Reprocessing…" : "Test with different pipeline"}
        </button>
      ) : null}
    </div>
  );
}

function Metric({ label, value }) {
  return (
    <div className="rounded-lg bg-navy-deep px-3 py-2">
      <p className="text-[10px] uppercase tracking-wide text-white/40">{label}</p>
      <p className="mt-1 text-sm font-medium text-gold">{value ?? "—"}</p>
    </div>
  );
}
