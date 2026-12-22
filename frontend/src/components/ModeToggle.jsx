import { Cpu, Layers } from "lucide-react";

const MODES = [
  {
    id: "parallel",
    label: "Parallel Batch",
    detail: "ThreadPool + batched tensor",
    Icon: Layers,
  },
  {
    id: "sequential",
    label: "Sequential",
    detail: "Single-image loop",
    Icon: Cpu,
  },
];

export default function ModeToggle({ mode, onChange, disabled }) {
  return (
    <div
      role="radiogroup"
      aria-label="Inference mode"
      className="inline-flex rounded-lg border border-line bg-surface p-1"
    >
      {MODES.map(({ id, label, detail, Icon }) => {
        const active = mode === id;
        return (
          <button
            key={id}
            type="button"
            role="radio"
            aria-checked={active}
            disabled={disabled}
            onClick={() => onChange(id)}
            className={`flex items-center gap-2 rounded-md px-3 py-1.5 text-left transition-colors disabled:opacity-50 ${
              active
                ? "bg-botanical-tint text-botanical-bright ring-1 ring-botanical/40"
                : "text-ink-muted hover:bg-surface-elevated hover:text-ink"
            }`}
          >
            <Icon className="h-4 w-4 shrink-0" />
            <div>
              <div className="text-xs font-semibold leading-tight">{label}</div>
              <div className="hidden text-[11px] text-ink-subtle sm:block">{detail}</div>
            </div>
          </button>
        );
      })}
    </div>
  );
}
