import { useEffect, useState } from "react";
import { AlertCircle, Leaf, Loader2, Play } from "lucide-react";
import { fetchHealth, predictImages } from "./api.js";
import BenchmarkBar from "./components/BenchmarkBar.jsx";
import DropZone from "./components/DropZone.jsx";
import ModeToggle from "./components/ModeToggle.jsx";
import PredictionCard from "./components/PredictionCard.jsx";

function HealthPill({ health, healthError }) {
  if (healthError) {
    return (
      <span className="inline-flex items-center gap-2 rounded-full border border-danger/40 bg-danger-tint px-3 py-1 text-xs text-danger">
        <span className="h-2 w-2 rounded-full bg-danger" />
        API unreachable
      </span>
    );
  }
  if (!health) {
    return (
      <span className="inline-flex items-center gap-2 rounded-full border border-line bg-surface px-3 py-1 text-xs text-ink-muted">
        <span className="h-2 w-2 rounded-full bg-ink-subtle" />
        Checking model...
      </span>
    );
  }
  if (!health.loaded) {
    return (
      <span className="inline-flex items-center gap-2 rounded-full border border-warn/40 bg-warn-tint px-3 py-1 text-xs text-warn">
        <span className="h-2 w-2 rounded-full bg-warn" />
        Model unloaded
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-2 rounded-full border border-botanical/35 bg-botanical-tint px-3 py-1 font-mono text-xs text-botanical-bright tabular-nums">
      <span className="h-2 w-2 rounded-full bg-botanical" />
      {health.backbone} · T={health.temperature.toFixed(2)} · thr={health.confidence_threshold.toFixed(2)}
    </span>
  );
}

export default function App() {
  const [health, setHealth] = useState(null);
  const [healthError, setHealthError] = useState(null);
  const [items, setItems] = useState([]);
  const [mode, setMode] = useState("parallel");
  const [loading, setLoading] = useState(false);
  const [notice, setNotice] = useState(null);
  const [error, setError] = useState(null);
  const [results, setResults] = useState([]);
  const [activeTiming, setActiveTiming] = useState(null);
  const [timingByMode, setTimingByMode] = useState({});

  useEffect(() => {
    let active = true;
    fetchHealth()
      .then((data) => {
        if (active) {
          setHealth(data);
          setHealthError(null);
        }
      })
      .catch((err) => {
        if (active) {
          setHealthError(err.message);
        }
      });
    return () => {
      active = false;
    };
  }, []);

  function handleItemsChange(nextItems) {
    setItems(nextItems);
    setResults([]);
    setActiveTiming(null);
    setTimingByMode({});
    setError(null);
  }

  async function handleClassify() {
    if (items.length === 0 || loading) return;
    setLoading(true);
    setError(null);
    try {
      const response = await predictImages(
        items.map((item) => item.file),
        mode
      );
      const timing = {
        count: response.count,
        mode: response.mode,
        preprocess_ms: response.preprocess_ms,
        inference_ms: response.inference_ms,
        total_ms: response.total_ms,
        throughput_img_per_sec: response.throughput_img_per_sec,
      };
      setResults(
        response.results.map((result, idx) => ({
          ...result,
          id: items[idx]?.id ?? `${result.filename}-${idx}`,
          previewUrl: items[idx]?.previewUrl ?? null,
        }))
      );
      setActiveTiming(timing);
      setTimingByMode((prev) => ({ ...prev, [timing.mode]: timing }));
    } catch (err) {
      setError(err.message || "Classification failed");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="min-h-screen bg-canvas text-ink">
      <header className="border-b border-line bg-surface/80 backdrop-blur-xs">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-4 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-botanical/30 bg-botanical-tint text-botanical-bright">
              <Leaf className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center gap-2.5">
                <h1 className="text-base font-semibold tracking-tight text-ink">
                  Flower Species Identifier
                </h1>
                <span className="rounded-md border border-line bg-surface-elevated px-2 py-0.5 font-mono text-[11px] text-ink-muted">
                  {health?.num_classes ?? 102} species
                </span>
              </div>
              <p className="text-xs text-ink-subtle">
                Flowers102 · Temperature-scaled confidence &amp; CPU batch throughput
              </p>
            </div>
          </div>

          <HealthPill health={health} healthError={healthError} />
        </div>
      </header>

      <main className="mx-auto max-w-6xl space-y-5 px-4 py-6 sm:px-6">
        <DropZone
          items={items}
          onChange={handleItemsChange}
          onNotice={setNotice}
          disabled={loading}
        />

        <div className="flex flex-wrap items-center justify-between gap-3">
          <ModeToggle mode={mode} onChange={setMode} disabled={loading} />

          <button
            type="button"
            onClick={handleClassify}
            disabled={items.length === 0 || loading}
            className="inline-flex items-center gap-2 rounded-lg bg-botanical px-4 py-2.5 text-sm font-semibold text-canvas transition-colors hover:bg-botanical-bright disabled:cursor-not-allowed disabled:bg-surface-elevated disabled:text-ink-subtle"
          >
            {loading ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Running inference...
              </>
            ) : (
              <>
                <Play className="h-4 w-4" />
                Classify {items.length > 0 ? `(${items.length})` : ""}
              </>
            )}
          </button>
        </div>

        {(notice || error) && (
          <div
            className={`flex items-start gap-2.5 rounded-lg border px-3.5 py-2.5 text-xs ${
              error
                ? "border-danger/40 bg-danger-tint text-danger"
                : "border-warn/40 bg-warn-tint text-warn"
            }`}
          >
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
            <span>{error || notice}</span>
          </div>
        )}

        <BenchmarkBar activeTiming={activeTiming} timingByMode={timingByMode} />

        {results.length > 0 && (
          <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {results.map((item) => (
              <PredictionCard key={item.id} item={item} previewUrl={item.previewUrl} />
            ))}
          </section>
        )}
      </main>
    </div>
  );
}
