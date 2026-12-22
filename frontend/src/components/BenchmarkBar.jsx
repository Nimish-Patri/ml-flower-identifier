import { Activity, Clock, Gauge, Zap } from "lucide-react";

function Metric({ icon: Icon, label, value, accent = false }) {
  return (
    <div className="flex items-center gap-2.5 rounded-lg border border-line bg-canvas/50 px-3 py-2">
      <Icon className={`h-4 w-4 shrink-0 ${accent ? "text-botanical-bright" : "text-ink-subtle"}`} />
      <div className="min-w-0">
        <div className="text-[11px] uppercase tracking-wider text-ink-subtle">{label}</div>
        <div
          className={`font-mono text-sm font-semibold tabular-nums ${
            accent ? "text-botanical-bright" : "text-ink"
          }`}
        >
          {value}
        </div>
      </div>
    </div>
  );
}

export default function BenchmarkBar({ activeTiming, timingByMode }) {
  if (!activeTiming) return null;

  const oppositeMode = activeTiming.mode === "parallel" ? "sequential" : "parallel";
  const oppositeTiming = timingByMode[oppositeMode];
  const oppositeLabel = oppositeMode === "parallel" ? "Parallel Batch" : "Sequential";

  let speedupText = null;
  let speedupPositive = true;
  if (oppositeTiming && activeTiming.total_ms > 0) {
    const ratio = oppositeTiming.total_ms / activeTiming.total_ms;
    speedupPositive = ratio >= 1;
    speedupText = `${ratio.toFixed(2)}x vs ${oppositeLabel}`;
  }

  return (
    <section className="rounded-xl border border-line bg-surface p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-xs text-ink-muted">
          <span className="font-semibold text-ink">
            {activeTiming.mode === "parallel" ? "Parallel Batch" : "Sequential"}
          </span>
          <span className="text-line-strong">/</span>
          <span className="font-mono tabular-nums">
            {activeTiming.count} {activeTiming.count === 1 ? "image" : "images"}
          </span>
        </div>

        {speedupText ? (
          <span
            className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 font-mono text-xs font-medium tabular-nums ${
              speedupPositive
                ? "border-botanical/40 bg-botanical-tint text-botanical-bright"
                : "border-warn/40 bg-warn-tint text-warn"
            }`}
          >
            <Zap className="h-3.5 w-3.5" />
            {speedupText}
          </span>
        ) : (
          <span className="text-xs text-ink-subtle">
            Run {oppositeLabel} on this batch to compare speedup
          </span>
        )}
      </div>

      <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
        <Metric icon={Clock} label="Preprocess" value={`${activeTiming.preprocess_ms.toFixed(1)} ms`} />
        <Metric icon={Activity} label="Inference" value={`${activeTiming.inference_ms.toFixed(1)} ms`} />
        <Metric icon={Clock} label="Total" value={`${activeTiming.total_ms.toFixed(1)} ms`} />
        <Metric
          icon={Gauge}
          label="Throughput"
          value={`${activeTiming.throughput_img_per_sec.toFixed(2)} img/s`}
          accent
        />
      </div>
    </section>
  );
}
