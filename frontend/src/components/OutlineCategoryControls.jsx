export const OUTLINE_CATEGORY_OPTIONS = [
  { value: "auto", label: "Auto (LLM decides)" },
  { value: "none", label: "No outline units" },
  { value: "single", label: "Single unit for document" },
  { value: "multiple", label: "Multiple units" },
];

export default function OutlineCategoryControls({
  mode,
  onModeChange,
  hint,
  onHintChange,
  disabled = false,
}) {
  return (
    <fieldset className="mt-4 space-y-2 border-t border-white/10 pt-4" disabled={disabled}>
      <p className="text-xs font-semibold uppercase tracking-wide text-gold">Outline units</p>
      <p className="text-xs text-white/50">
        Optional document divisions above topics (e.g. Unit One). Not the same as library
        categories.
      </p>
      <div className="grid gap-2 sm:grid-cols-2">
        {OUTLINE_CATEGORY_OPTIONS.map((option) => (
          <label
            key={option.value}
            className={`flex cursor-pointer items-center gap-2 rounded-lg border px-3 py-2 text-xs ${
              mode === option.value
                ? "border-cyan-pill text-gold"
                : "border-white/15 text-white/70"
            }`}
          >
            <input
              type="radio"
              name="outline-category-mode"
              value={option.value}
              checked={mode === option.value}
              onChange={() => onModeChange(option.value)}
            />
            {option.label}
          </label>
        ))}
      </div>
      {mode === "single" || mode === "multiple" || mode === "auto" ? (
        <label className="block text-xs text-white/70">
          Known unit label (optional)
          <input
            type="text"
            className="mt-1 w-full rounded-lg border border-white/15 bg-navy-deep px-3 py-2 text-sm text-white outline-none focus:border-cyan-pill"
            placeholder='e.g. "Unit One"'
            value={hint}
            disabled={disabled}
            onChange={(event) => onHintChange(event.target.value)}
          />
        </label>
      ) : null}
    </fieldset>
  );
}
