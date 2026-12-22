const MAX_BATCH_SIZE = 30;
const MAX_FILE_BYTES = 8 * 1024 * 1024;

export { MAX_BATCH_SIZE, MAX_FILE_BYTES };

async function parseError(response) {
  try {
    const body = await response.json();
    if (body?.detail) {
      return typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    }
  } catch {
    // Fall back to HTTP status text when response is not JSON.
  }
  return `Request failed (${response.status} ${response.statusText})`;
}

export async function fetchHealth() {
  const response = await fetch("/api/health");
  if (!response.ok) {
    throw new Error(await parseError(response));
  }
  return response.json();
}

export async function predictImages(files, mode) {
  if (files.length === 1) {
    const formData = new FormData();
    formData.append("file", files[0]);
    const response = await fetch("/api/predict", {
      method: "POST",
      body: formData,
    });
    if (!response.ok) {
      throw new Error(await parseError(response));
    }
    const data = await response.json();
    const totalMs = data.timing?.total_ms ?? 0;
    const throughput = totalMs > 0 ? Number((1000 / totalMs).toFixed(2)) : 0;
    return {
      count: 1,
      mode,
      preprocess_ms: data.timing?.preprocess_ms ?? 0,
      inference_ms: data.timing?.inference_ms ?? 0,
      total_ms: totalMs,
      throughput_img_per_sec: throughput,
      results: [
        {
          filename: data.filename,
          predictions: data.predictions,
          is_low_confidence: data.is_low_confidence,
        },
      ],
    };
  }

  const formData = new FormData();
  for (const file of files) {
    formData.append("files", file);
  }
  const params = new URLSearchParams({ mode });
  const response = await fetch(`/api/predict/batch?${params.toString()}`, {
    method: "POST",
    body: formData,
  });
  if (!response.ok) {
    throw new Error(await parseError(response));
  }
  return response.json();
}
