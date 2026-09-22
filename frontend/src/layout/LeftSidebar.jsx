import { PillButton } from "./ui.jsx";
import CategoryTree from "./CategoryTree.jsx";

const LEFT_ACTIONS = [
  { id: "create-category", label: "create new category" },
  { id: "upload", label: "create new upload (independent or subcategory)" },
  { id: "list", label: "category list" },
];

export default function LeftSidebar({
  open,
  onToggle,
  leftAction,
  onLeftAction,
  categories,
  categoryId,
  docId,
  onSelectCategory,
  onSelectDocument,
  loading,
  error,
}) {
  if (!open) {
    return (
      <aside className="flex w-14 shrink-0 flex-col items-center gap-3 border-r border-white/10 bg-navy-panel py-4">
        <button
          type="button"
          className="flex h-9 w-9 items-center justify-center rounded-md border border-gold text-[10px] font-semibold text-gold"
          onClick={onToggle}
          aria-label="Expand library sidebar"
        >
          SQ
        </button>
      </aside>
    );
  }

  return (
    <aside className="flex w-72 shrink-0 flex-col border-r border-white/10 bg-navy-panel p-5">
      <div className="mb-6 flex items-start justify-between gap-2">
        <div className="rounded-xl border-2 border-gold px-4 py-2">
          <h1 className="text-lg font-semibold tracking-[0.18em] text-gold">SOCRAQUERY</h1>
        </div>
        <button
          type="button"
          className="mt-1 text-xs text-gold/80 hover:text-gold"
          onClick={onToggle}
        >
          Collapse
        </button>
      </div>

      <nav className="flex flex-col gap-3">
        {LEFT_ACTIONS.map((action) => (
          <PillButton
            key={action.id}
            active={leftAction === action.id}
            onClick={() => onLeftAction(action.id)}
          >
            {action.label}
          </PillButton>
        ))}
      </nav>

      <div className="mt-6 min-h-0 flex-1 overflow-y-auto">
        {leftAction === "upload" ? (
          <p className="mb-3 text-xs leading-5 text-gold/80">
            Choose independent or a category, then pick pipeline A, B, or C in the upload dialog.
          </p>
        ) : null}
        <CategoryTree
          categories={categories}
          categoryId={categoryId}
          docId={docId}
          onSelectCategory={onSelectCategory}
          onSelectDocument={onSelectDocument}
          loading={loading}
          error={error}
        />
      </div>
    </aside>
  );
}
