import { AlertTriangle } from "lucide-react";

export default function PredictionCard({ item, previewUrl }) {
  const top = item.predictions[0];

  return (
    <article className="flex flex-col overflow-hidden rounded-xl border border-line bg-surface transition-colors hover:border-line-strong">
      <div className="relative aspect-[4/3] w-full overflow-hidden bg-canvas">
        {previewUrl && (
          <img
            src={previewUrl}
            alt={item.filename}
            className="h-full w-full object-cover"
          />
        )}
        {item.is_low_confidence && (
          <div className="absolute right-2.5 bottom-2.5 left-2.5 flex items-center gap-1.5 rounded-md border border-warn/50 bg-warn-tint/95 px-2.5 py-1.5 text-xs font-medium text-warn backdrop-blur-xs">
            <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
            <span>Low confidence: possibly not a flower</span>
          </div>
        )}
      </div>

      <div className="flex flex-1 flex-col p-4">
        <div className="mb-3 flex items-baseline justify-between gap-2">
          <h3 className="truncate text-sm font-semibold text-ink">
            {top ? top.species : "Unknown"}
          </h3>
          <span className="shrink-0 truncate font-mono text-[11px] text-ink-subtle max-w-28">
            {item.filename}
          </span>
        </div>

        <div className="space-y-2.5">
          {item.predictions.map((pred, index) => {
            const pct = Math.max(0, Math.min(100, pred.confidence * 100));
            const isPrimary = index === 0;
            return (
              <div key={`${pred.species}-${index}`}>
                <div className="mb-1 flex items-center justify-between gap-2 text-xs">
                  <span
                    className={`truncate ${
                      isPrimary ? "font-medium text-ink" : "text-ink-muted"
                    }`}
                  >
                    {pred.species}
                  </span>
                  <span className="shrink-0 font-mono text-ink-muted tabular-nums">
                    {pct.toFixed(1)}%
                  </span>
                </div>
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-canvas">
                  <div
                    className={`h-full rounded-full transition-all ${
                      isPrimary
                        ? item.is_low_confidence
                          ? "bg-warn"
                          : "bg-botanical"
                        : "bg-line-strong"
                    }`}
                    style={{ width: `${pct}%` }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </article>
  );
}
