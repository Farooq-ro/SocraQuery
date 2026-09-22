import { PillButton, TOOLS } from "./ui.jsx";

export default function ToolSidebar({ open, onToggle, tool, onTool }) {
  if (!open) {
    return (
      <aside className="flex w-14 shrink-0 flex-col items-center gap-3 border-r border-white/10 bg-navy-panel py-4">
        <button
          type="button"
          className="flex h-8 w-8 items-center justify-center rounded-md border border-white/20 text-gold"
          onClick={onToggle}
          aria-label="Expand tools sidebar"
        >
          ··
        </button>
        {TOOLS.map((item) => (
          <button
            key={item.id}
            type="button"
            title={item.label}
            onClick={() => onTool(item.id)}
            className={`h-8 w-8 rounded-md text-[10px] uppercase ${
              tool === item.id ? "bg-cyan-pill text-navy-deep" : "bg-navy-deep text-gold"
            }`}
          >
            {item.label.slice(0, 1)}
          </button>
        ))}
      </aside>
    );
  }

  return (
    <aside className="flex w-48 shrink-0 flex-col border-r border-white/10 bg-navy-panel p-4">
      <div className="mb-6 flex items-center justify-end">
        <button
          type="button"
          className="text-xs text-gold/80 hover:text-gold"
          onClick={onToggle}
        >
          Collapse
        </button>
      </div>

      <nav className="flex flex-col gap-3">
        {TOOLS.map((item) => (
          <PillButton
            key={item.id}
            active={tool === item.id}
            onClick={() => onTool(item.id)}
          >
            {item.label}
          </PillButton>
        ))}
      </nav>
    </aside>
  );
}
