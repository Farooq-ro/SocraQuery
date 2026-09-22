export const TOOLS = [
  { id: "study", label: "study" },
  { id: "summary", label: "summary" },
  { id: "quiz", label: "quiz" },
  { id: "chat", label: "chat" },
  { id: "statistics", label: "statistics" },
];

export function PillButton({ children, onClick, active = false, disabled = false, className = "" }) {
  return (
    <button
      type="button"
      disabled={disabled}
      onClick={onClick}
      className={`w-full rounded-full px-4 py-2.5 text-sm font-medium capitalize text-navy-deep transition ${
        active ? "bg-white shadow-inner" : "bg-cyan-pill hover:brightness-110"
      } disabled:opacity-40 ${className}`}
    >
      {children}
    </button>
  );
}
