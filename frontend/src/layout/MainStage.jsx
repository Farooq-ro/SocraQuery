import StructurePanel from "../components/StructurePanel.jsx";
import ChatPane from "../panes/ChatPane.jsx";
import QuizPane from "../panes/QuizPane.jsx";
import StatisticsPane from "../panes/StatisticsPane.jsx";
import StudyPane from "../panes/StudyPane.jsx";
import SummaryPane from "../panes/SummaryPane.jsx";

export default function MainStage({
  tool,
  leftAction,
  categoryId,
  docId,
  categoryName,
  docName,
  hasDocuments,
  onStructureChange,
}) {
  const structureRail = docId ? (
    <aside className="hidden w-72 shrink-0 overflow-y-auto border-l border-white/10 bg-navy-panel p-4 xl:block">
      <h3 className="text-xs font-semibold uppercase tracking-wide text-gold">Document structure</h3>
      <div className="mt-3">
        <StructurePanel docId={docId} compact onStructureChange={onStructureChange} />
      </div>
    </aside>
  ) : null;

  if (tool === "chat") {
    return (
      <div className="flex min-h-0 min-w-0 flex-1">
        <ChatPane
          categoryId={categoryId}
          docId={docId}
          categoryName={categoryName}
          docName={docName}
          hasDocuments={hasDocuments}
        />
        {structureRail}
      </div>
    );
  }

  if (tool === "study") {
    return (
      <div className="flex min-h-0 min-w-0 flex-1">
        <StudyPane docId={docId} docName={docName} />
        {structureRail}
      </div>
    );
  }

  if (tool === "summary") {
    return (
      <div className="flex min-h-0 min-w-0 flex-1">
        <SummaryPane docId={docId} docName={docName} />
        {structureRail}
      </div>
    );
  }

  if (tool === "quiz") {
    return (
      <div className="flex min-h-0 min-w-0 flex-1">
        <QuizPane docId={docId} docName={docName} />
        {structureRail}
      </div>
    );
  }

  if (tool === "statistics") {
    return (
      <div className="flex min-h-0 min-w-0 flex-1">
        <StatisticsPane docId={docId} docName={docName} onStructureChange={onStructureChange} />
        {structureRail}
      </div>
    );
  }

  const parts = [];
  if (leftAction) parts.push(`library: ${leftAction.replaceAll("-", " ")}`);
  if (categoryName) parts.push(`category ${categoryName}`);
  if (docName) parts.push(`document ${docName}`);
  if (tool) parts.push(`tool: ${tool}`);

  return (
    <div className="flex min-h-0 min-w-0 flex-1">
      <main className="flex min-w-0 flex-1 items-center justify-center bg-navy px-8">
        <div className="max-w-lg text-center">
          <p className="text-sm leading-7 text-gold">
            {parts.length === 0
              ? "Pick a category or PDF on the left, then choose a tool."
              : parts.join(" · ")}
          </p>
          {docId ? (
            <div className="mt-6 text-left">
              <StructurePanel docId={docId} onStructureChange={onStructureChange} />
            </div>
          ) : null}
        </div>
      </main>
      {structureRail}
    </div>
  );
}
