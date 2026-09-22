const configuredBase = (import.meta.env.VITE_API_BASE || "").trim();
export const API_BASE = configuredBase || "http://127.0.0.1:8000";

function apiUrl(path) {
  if (API_BASE) return `${API_BASE}${path}`;
  return path;
}

async function readDetail(response, fallback) {
  const data = await response.json().catch(() => ({}));
  if (typeof data.detail === "string") return data.detail;
  return fallback;
}

function connectionError() {
  return new Error(
    "Cannot reach the API. Start the backend from the project root with: .\\venv\\Scripts\\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000",
  );
}

async function request(path, options) {
  try {
    return await fetch(apiUrl(path), options);
  } catch (error) {
    if (error instanceof TypeError) throw connectionError();
    throw error;
  }
}

export async function checkApiHealth() {
  try {
    const response = await request("/api/categories");
    return response.ok;
  } catch {
    return false;
  }
}

export async function fetchCategories() {
  const response = await request("/api/categories");
  if (!response.ok) throw new Error(await readDetail(response, "Could not load categories."));
  const data = await response.json();
  return data.categories || [];
}

export async function createCategory(name) {
  const response = await request("/api/categories", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name }),
  });
  if (!response.ok) throw new Error(await readDetail(response, "Could not create category."));
  return response.json();
}

export async function stageUpload(file, categoryId) {
  const body = new FormData();
  body.append("file", file);
  if (categoryId) body.append("category_id", categoryId);
  const response = await request("/api/upload/stage", {
    method: "POST",
    body,
  });
  if (!response.ok) throw new Error(await readDetail(response, "Could not stage upload."));
  return response.json();
}

export async function processUpload(
  uploadId,
  pipeline,
  categoryId,
  { outlineCategoryMode = "auto", outlineCategoryHint = "" } = {},
) {
  const payload = { pipeline, outline_category_mode: outlineCategoryMode };
  if (categoryId) payload.category_id = categoryId;
  const hint = (outlineCategoryHint || "").trim();
  if (hint) payload.outline_category_hint = hint;
  const response = await request(`/api/upload/${uploadId}/process`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!response.ok) throw new Error(await readDetail(response, "Upload processing failed."));
  return response.json();
}

export async function fetchDocumentStructure(docId) {
  const response = await request(`/api/documents/${docId}/structure`);
  if (!response.ok) throw new Error(await readDetail(response, "Could not load structure."));
  return response.json();
}

export async function acceptStructure(docId) {
  const response = await request(`/api/documents/${docId}/structure/accept`, {
    method: "POST",
  });
  if (!response.ok) throw new Error(await readDetail(response, "Could not confirm structure."));
  return response.json();
}

export async function rebuildStructure(docId) {
  const response = await request(`/api/documents/${docId}/structure/rebuild`, {
    method: "POST",
  });
  if (!response.ok) throw new Error(await readDetail(response, "Could not start rebuild."));
  return response.json();
}

export async function pollStructureRebuild(docId) {
  const response = await request(`/api/documents/${docId}/structure/rebuild`);
  if (!response.ok) throw new Error(await readDetail(response, "Could not poll rebuild."));
  return response.json();
}

export async function reprocessDocument(
  docId,
  pipeline,
  { outlineCategoryMode = "auto", outlineCategoryHint = "" } = {},
) {
  const payload = { pipeline, outline_category_mode: outlineCategoryMode };
  const hint = (outlineCategoryHint || "").trim();
  if (hint) payload.outline_category_hint = hint;
  const response = await request(`/api/documents/${docId}/reprocess`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!response.ok) throw new Error(await readDetail(response, "Reprocessing failed."));
  return response.json();
}

export async function uploadPdf(file, categoryId) {
  const staged = await stageUpload(file, categoryId);
  return processUpload(staged.upload_id, "B", staged.category_id);
}

export async function fetchHistory({ docId, categoryId, scope }) {
  const path =
    scope === "category"
      ? `/api/chat/history/category/${categoryId}`
      : `/api/chat/history/${docId}`;
  const response = await request(path);
  if (!response.ok) throw new Error(await readDetail(response, "Could not load chat history."));
  const data = await response.json();
  return data.messages || [];
}

export async function clearHistory({ docId, categoryId, scope }) {
  const path =
    scope === "category"
      ? `/api/chat/history/category/${categoryId}`
      : `/api/chat/history/${docId}`;
  const response = await request(path, { method: "DELETE" });
  if (!response.ok) throw new Error(await readDetail(response, "Could not clear chat."));
}

export function parseSseBuffer(buffer, onEvent) {
  const parts = buffer.split("\n\n");
  const rest = parts.pop() ?? "";
  for (const chunk of parts) {
    const line = chunk
      .split("\n")
      .filter((row) => row.startsWith("data:"))
      .map((row) => row.slice(5).trim())
      .join("");
    if (!line) continue;
    try {
      onEvent(JSON.parse(line));
    } catch {
      onEvent({ token: line });
    }
  }
  return rest;
}

export async function streamChat({ prompt, mode, docId, categoryId, scope, onToken }) {
  const payload = { prompt, mode, scope };
  if (scope === "category") payload.category_id = categoryId;
  else payload.doc_id = docId;

  const response = await request("/api/chat/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!response.ok || !response.body) {
    throw new Error(await readDetail(response, "Stream failed."));
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    buffer = parseSseBuffer(buffer, onToken);
  }
}

export async function fetchStudy(docId) {
  const response = await request(`/api/study/${docId}`);
  if (!response.ok) throw new Error(await readDetail(response, "Could not load study topics."));
  return response.json();
}

export async function fetchStudyMaterial(docId, topic) {
  const response = await request(
    `/api/study/${docId}/material?topic=${encodeURIComponent(topic)}`,
  );
  if (!response.ok) throw new Error(await readDetail(response, "Could not load study material."));
  return response.json();
}

export async function fetchTopicSummary(docId, topic) {
  const response = await request(
    `/api/study/${docId}/summary?topic=${encodeURIComponent(topic)}`,
  );
  if (!response.ok) throw new Error(await readDetail(response, "Could not generate summary."));
  return response.json();
}

export async function generateQuiz(docId, { topic, questions, difficulty }) {
  const response = await request(`/api/quiz/${docId}/generate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ topic, questions, difficulty }),
  });
  if (!response.ok) throw new Error(await readDetail(response, "Quiz generation failed."));
  return response.json();
}

export async function gradeQuiz(quizId, answers) {
  const response = await request("/api/quiz/grade", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ quiz_id: quizId, answers }),
  });
  if (!response.ok) throw new Error(await readDetail(response, "Could not grade quiz."));
  return response.json();
}

export async function fetchStatistics(docId) {
  const response = await request(`/api/statistics/${docId}`);
  if (!response.ok) throw new Error(await readDetail(response, "Could not load statistics."));
  return response.json();
}
