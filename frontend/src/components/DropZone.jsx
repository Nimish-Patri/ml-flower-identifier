import { useEffect, useRef, useState } from "react";
import { ImagePlus, Trash2, Upload, X } from "lucide-react";
import { MAX_BATCH_SIZE, MAX_FILE_BYTES } from "../api.js";

function createQueueItem(file) {
  return {
    id: `${file.name}-${file.size}-${file.lastModified}-${crypto.randomUUID()}`,
    file,
    previewUrl: URL.createObjectURL(file),
  };
}

export default function DropZone({ items, onChange, onNotice, disabled }) {
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef(null);
  const latestItemsRef = useRef(items);

  useEffect(() => {
    latestItemsRef.current = items;
  }, [items]);

  // Revoke any remaining object URLs when the workspace unmounts.
  useEffect(() => {
    return () => {
      for (const item of latestItemsRef.current) {
        URL.revokeObjectURL(item.previewUrl);
      }
    };
  }, []);

  function addFiles(fileList) {
    const incoming = Array.from(fileList || []);
    if (incoming.length === 0) return;

    const valid = [];
    const notices = [];
    for (const file of incoming) {
      if (!file.type.startsWith("image/")) {
        notices.push(`Skipped non-image file: ${file.name}`);
        continue;
      }
      if (file.size > MAX_FILE_BYTES) {
        notices.push(`Skipped ${file.name} (exceeds 8 MB limit)`);
        continue;
      }
      valid.push(file);
    }

    const availableSlots = MAX_BATCH_SIZE - items.length;
    if (valid.length > availableSlots) {
      notices.push(`Maximum ${MAX_BATCH_SIZE} images per batch; extra files were ignored.`);
    }

    const accepted = valid.slice(0, Math.max(0, availableSlots)).map(createQueueItem);
    if (accepted.length > 0) {
      onChange([...items, ...accepted]);
    }
    onNotice(notices.length > 0 ? notices[0] : null);
  }

  function removeItem(id) {
    const target = items.find((item) => item.id === id);
    if (target) {
      URL.revokeObjectURL(target.previewUrl);
    }
    onChange(items.filter((item) => item.id !== id));
  }

  function clearAll() {
    for (const item of items) {
      URL.revokeObjectURL(item.previewUrl);
    }
    onChange([]);
    onNotice(null);
  }

  function handleDrop(event) {
    event.preventDefault();
    setDragging(false);
    if (!disabled) {
      addFiles(event.dataTransfer.files);
    }
  }

  function handleInputChange(event) {
    addFiles(event.target.files);
    event.target.value = "";
  }

  return (
    <section className="rounded-xl border border-line bg-surface p-4 sm:p-5">
      <div
        role="button"
        tabIndex={0}
        onClick={() => !disabled && inputRef.current?.click()}
        onKeyDown={(e) => {
          if (!disabled && (e.key === "Enter" || e.key === " ")) {
            e.preventDefault();
            inputRef.current?.click();
          }
        }}
        onDragOver={(e) => {
          e.preventDefault();
          if (!disabled) setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={handleDrop}
        className={`flex cursor-pointer flex-col items-center justify-center rounded-lg border border-dashed px-6 py-8 text-center transition-colors ${
          dragging
            ? "border-botanical bg-botanical-tint/60"
            : "border-line-strong bg-canvas/40 hover:border-botanical/70 hover:bg-surface-elevated/50"
        } ${disabled ? "pointer-events-none opacity-60" : ""}`}
      >
        <input
          ref={inputRef}
          type="file"
          accept="image/*"
          multiple
          onChange={handleInputChange}
          className="hidden"
        />
        <div className="mb-3 flex h-11 w-11 items-center justify-center rounded-lg border border-line bg-surface-elevated text-botanical-bright">
          {items.length > 0 ? <ImagePlus className="h-5 w-5" /> : <Upload className="h-5 w-5" />}
        </div>
        <p className="text-sm font-medium text-ink">
          Drop flower images here or click to browse
        </p>
        <p className="mt-1 text-xs text-ink-muted">
          Up to {MAX_BATCH_SIZE} images per batch (JPEG, PNG, WebP, max 8 MB each)
        </p>
      </div>

      {items.length > 0 && (
        <div className="mt-4">
          <div className="mb-2.5 flex items-center justify-between">
            <span className="font-mono text-xs text-ink-muted tabular-nums">
              {items.length} / {MAX_BATCH_SIZE} queued
            </span>
            <button
              type="button"
              onClick={clearAll}
              disabled={disabled}
              className="inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium text-ink-muted transition-colors hover:bg-surface-elevated hover:text-ink disabled:opacity-50"
            >
              <Trash2 className="h-3.5 w-3.5" />
              Clear batch
            </button>
          </div>

          <div className="flex flex-wrap gap-2">
            {items.map((item) => (
              <div
                key={item.id}
                className="group relative flex items-center gap-2 rounded-lg border border-line bg-surface-elevated/80 py-1 pr-2 pl-1.5"
              >
                <img
                  src={item.previewUrl}
                  alt={item.file.name}
                  className="h-7 w-7 rounded object-cover"
                />
                <span className="max-w-36 truncate text-xs text-ink-muted">
                  {item.file.name}
                </span>
                <button
                  type="button"
                  onClick={() => removeItem(item.id)}
                  disabled={disabled}
                  aria-label={`Remove ${item.file.name}`}
                  className="rounded p-0.5 text-ink-subtle transition-colors hover:bg-line hover:text-ink disabled:opacity-40"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}
