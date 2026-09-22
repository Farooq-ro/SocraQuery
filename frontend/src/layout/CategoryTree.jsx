export default function CategoryTree({
  categories,
  categoryId,
  docId,
  onSelectCategory,
  onSelectDocument,
  loading,
  error,
}) {
  if (loading) {
    return <p className="text-xs text-gold/80">Loading categories…</p>;
  }
  if (error) {
    return <p className="text-xs text-rose-400">{error}</p>;
  }
  if (!categories.length) {
    return (
      <p className="text-xs leading-5 text-gold/80">
        No categories yet. Use create new category.
      </p>
    );
  }

  return (
    <ul className="space-y-2">
      {categories.map((category) => {
        const selected = category.category_id === categoryId && !docId;
        const docs = category.documents || [];
        return (
          <li key={category.category_id}>
            <button
              type="button"
              className={`w-full rounded-lg px-2 py-1.5 text-left text-sm ${
                selected ? "bg-white/15 text-gold" : "text-gold/90 hover:bg-white/5"
              }`}
              onClick={() => onSelectCategory(category.category_id)}
            >
              {category.name}
            </button>
            {docs.length ? (
              <ul className="ml-3 mt-1 space-y-1 border-l border-white/10 pl-3">
                {docs.map((doc) => {
                  const docSelected = doc.doc_id === docId;
                  return (
                    <li key={doc.doc_id}>
                      <button
                        type="button"
                        className={`w-full rounded-md px-2 py-1 text-left text-xs ${
                          docSelected
                            ? "bg-cyan-pill/30 text-white"
                            : "text-white/80 hover:bg-white/5"
                        }`}
                        onClick={() =>
                          onSelectDocument(category.category_id, doc.doc_id)
                        }
                      >
                        {doc.filename}
                      </button>
                    </li>
                  );
                })}
              </ul>
            ) : (
              <p className="ml-3 mt-1 text-[11px] text-white/40">No PDFs yet</p>
            )}
          </li>
        );
      })}
    </ul>
  );
}
