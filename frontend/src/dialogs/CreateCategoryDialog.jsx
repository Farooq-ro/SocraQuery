import { useState } from "react";

export default function CreateCategoryDialog({ open, onClose, onCreate }) {
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  if (!open) return null;

  async function submit(event) {
    event.preventDefault();
    const trimmed = name.trim();
    if (!trimmed || busy) return;
    setBusy(true);
    setError("");
    try {
      await onCreate(trimmed);
      setName("");
      onClose();
    } catch (exc) {
      setError(exc.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="fixed inset-0 z-20 flex items-center justify-center bg-black/60 p-4">
      <form
        className="w-full max-w-sm rounded-2xl border border-gold/40 bg-navy-panel p-5 shadow-xl"
        onSubmit={submit}
      >
        <h2 className="text-sm font-semibold tracking-wide text-gold">Create new category</h2>
        <input
          className="mt-4 w-full rounded-lg border border-white/15 bg-navy-deep px-3 py-2 text-sm text-white outline-none focus:border-cyan-pill"
          placeholder="Category name"
          value={name}
          autoFocus
          onChange={(event) => setName(event.target.value)}
        />
        {error ? <p className="mt-2 text-xs text-rose-400">{error}</p> : null}
        <div className="mt-4 flex justify-end gap-2">
          <button
            type="button"
            className="rounded-full px-4 py-1.5 text-sm text-gold hover:text-white"
            onClick={onClose}
            disabled={busy}
          >
            Cancel
          </button>
          <button
            type="submit"
            className="rounded-full bg-cyan-pill px-4 py-1.5 text-sm font-medium text-navy-deep disabled:opacity-40"
            disabled={busy || !name.trim()}
          >
            {busy ? "Saving…" : "Create"}
          </button>
        </div>
      </form>
    </div>
  );
}
