import { useCallback, useEffect, useState } from "react";
import {
  checkApiHealth,
  createCategory,
  fetchCategories,
  fetchDocumentStructure,
} from "./api.js";
import CreateCategoryDialog from "./dialogs/CreateCategoryDialog.jsx";
import UploadDialog from "./dialogs/UploadDialog.jsx";
import LeftSidebar from "./layout/LeftSidebar.jsx";
import MainStage from "./layout/MainStage.jsx";
import ToolSidebar from "./layout/ToolSidebar.jsx";

export default function App() {
  const [leftOpen, setLeftOpen] = useState(true);
  const [midOpen, setMidOpen] = useState(true);
  const [tool, setTool] = useState(null);
  const [leftAction, setLeftAction] = useState("list");
  const [categoryId, setCategoryId] = useState(null);
  const [docId, setDocId] = useState(null);
  const [categories, setCategories] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [createOpen, setCreateOpen] = useState(false);
  const [uploadOpen, setUploadOpen] = useState(false);
  const [apiOnline, setApiOnline] = useState(true);
  const [docStructure, setDocStructure] = useState(null);

  const loadCategories = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      setCategories(await fetchCategories());
      setApiOnline(true);
    } catch (exc) {
      setError(exc.message);
      setApiOnline(false);
    } finally {
      setLoading(false);
    }
  }, []);

  const loadDocStructure = useCallback(async (nextDocId) => {
    if (!nextDocId) {
      setDocStructure(null);
      return;
    }
    try {
      setDocStructure(await fetchDocumentStructure(nextDocId));
    } catch {
      setDocStructure(null);
    }
  }, []);

  useEffect(() => {
    let active = true;
    checkApiHealth().then((online) => {
      if (active) setApiOnline(online);
    });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    loadCategories();
  }, [loadCategories]);

  useEffect(() => {
    loadDocStructure(docId);
  }, [docId, loadDocStructure]);

  function onLeftAction(action) {
    setLeftAction(action);
    if (action === "create-category") {
      setCreateOpen(true);
      setUploadOpen(false);
    } else if (action === "upload") {
      setUploadOpen(true);
      setCreateOpen(false);
    } else {
      setCreateOpen(false);
      setUploadOpen(false);
    }
  }

  function onSelectCategory(id) {
    setCategoryId(id);
    setDocId(null);
    setLeftAction("list");
  }

  function onSelectDocument(nextCategoryId, nextDocId) {
    setCategoryId(nextCategoryId);
    setDocId(nextDocId);
    setLeftAction("list");
  }

  async function onCreate(name) {
    const created = await createCategory(name);
    await loadCategories();
    setCategoryId(created.category_id);
    setDocId(null);
    setLeftAction("list");
  }

  async function onUploadComplete(uploaded) {
    await loadCategories();
    setCategoryId(uploaded.category_id);
    setDocId(uploaded.doc_id);
    setDocStructure(uploaded.structure || null);
    setLeftAction("list");
  }

  const selectedCategory = categories.find((item) => item.category_id === categoryId);
  const selectedDoc = (selectedCategory?.documents || []).find(
    (item) => item.doc_id === docId,
  );

  return (
    <div className="flex h-full min-h-0 flex-col bg-navy">
      {!apiOnline ? (
        <div className="shrink-0 border-b border-rose-500/40 bg-rose-950/60 px-4 py-2 text-center text-xs text-rose-200">
          Backend API is not running. Start it with{" "}
          <code className="text-rose-100">
            .\venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
          </code>
        </div>
      ) : null}
      {docId && docStructure?.validation_required ? (
        <div className="shrink-0 border-b border-gold/30 bg-gold/10 px-4 py-2 text-center text-xs text-gold">
          A detected structure is waiting for confirmation. You can continue studying, or confirm /
          rebuild it from the document structure panel.
        </div>
      ) : null}
      <div className="flex min-h-0 flex-1">
        <LeftSidebar
          open={leftOpen}
          onToggle={() => setLeftOpen((value) => !value)}
          leftAction={leftAction}
          onLeftAction={onLeftAction}
          categories={categories}
          categoryId={categoryId}
          docId={docId}
          onSelectCategory={onSelectCategory}
          onSelectDocument={onSelectDocument}
          loading={loading}
          error={error}
        />
        <ToolSidebar
          open={midOpen}
          onToggle={() => setMidOpen((value) => !value)}
          tool={tool}
          onTool={setTool}
        />
        <MainStage
          tool={tool}
          leftAction={leftAction}
          categoryId={categoryId}
          docId={docId}
          categoryName={selectedCategory?.name || ""}
          docName={selectedDoc?.filename || ""}
          hasDocuments={(selectedCategory?.documents || []).length > 0}
          onStructureChange={setDocStructure}
        />
        <CreateCategoryDialog
          open={createOpen}
          onClose={() => {
            setCreateOpen(false);
            setLeftAction("list");
          }}
          onCreate={onCreate}
        />
        <UploadDialog
          open={uploadOpen}
          onClose={() => {
            setUploadOpen(false);
            setLeftAction("list");
          }}
          onComplete={onUploadComplete}
          categories={categories}
          defaultCategoryId={categoryId || ""}
        />
      </div>
    </div>
  );
}
