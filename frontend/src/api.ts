// Tiny wrapper around fetch() for the FastAPI backend.
import type {
  AnalyzeResponse,
  CustomSkill,
  CustomSkillsResponse,
  HealthResponse,
  LlmInfo,
  RewriteCompare,
  RolePresetInfo,
  SamplesResponse,
} from "./types";

// set VITE_API_URL in frontend/.env to point somewhere else (see .env.example)
export const API_URL: string = (import.meta.env?.VITE_API_URL ?? "http://localhost:8000").replace(/\/+$/, "");

export interface AnalyzeInput {
  jobText: string;
  resumeFile?: File | null; // wins over resumeText, same as the API
  resumeText?: string;
  role: string; // "auto" or a role preset id
  semantic: boolean;
}

// /analyze is a multipart form so it can take a PDF/DOCX upload or pasted text
export function buildAnalyzeForm(input: AnalyzeInput): FormData {
  const form = new FormData();
  form.append("job_text", input.jobText);
  if (input.resumeFile) {
    form.append("resume", input.resumeFile, input.resumeFile.name);
  } else {
    form.append("resume_text", input.resumeText ?? "");
  }
  form.append("role", input.role);
  form.append("semantic", input.semantic ? "true" : "false");
  return form;
}

// FastAPI errors come back as {"detail": "..."} for our own HTTPExceptions,
// or {"detail": [{"loc": [...], "msg": "..."}]} when pydantic rejects the request
export function errorMessage(status: number, body: unknown): string {
  const detail = (body as { detail?: unknown } | null)?.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail) && detail.length) {
    return detail
      .map((d: { loc?: unknown[]; msg?: string }) => {
        const field = Array.isArray(d.loc) ? d.loc[d.loc.length - 1] : undefined;
        return field ? `${field}: ${d.msg}` : (d.msg ?? "invalid request");
      })
      .join("; ");
  }
  if (status === 0) return "can't reach the API, is the backend running?";
  return `request failed (HTTP ${status})`;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, init);
  } catch {
    // network error / CORS / server down: fetch throws instead of giving a status
    throw new Error(errorMessage(0, null));
  }
  const body = await res.json().catch(() => null); // DELETE sends back no body (204), that's fine
  if (!res.ok) throw new Error(errorMessage(res.status, body));
  return body as T;
}

export const getHealth = () => request<HealthResponse>("/health");
export const getRoles = () => request<RolePresetInfo[]>("/roles");
export const getSamples = () => request<SamplesResponse>("/samples");
export const analyze = (input: AnalyzeInput) =>
  request<AnalyzeResponse>("/analyze", { method: "POST", body: buildAnalyzeForm(input) });

// your own skill list: add a tool the report discovered so it gets scored from now on
export const getCustomSkills = () => request<CustomSkillsResponse>("/skills/custom");
export const addCustomSkill = (skill: string, category: string, aliases: string[] = []) =>
  request<CustomSkill>("/skills/custom", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ skill, category, aliases }),
  });
export const removeCustomSkill = (skill: string) =>
  request<null>(`/skills/custom/${encodeURIComponent(skill)}`, { method: "DELETE" });

// the "ask the LLM" button: only shown when getLlm() says the server has one
export const getLlm = () => request<LlmInfo>("/llm");
export const rewriteWithLlm = (bullet: string, role: string, tense: "past" | "present") =>
  request<RewriteCompare>("/bullets/rewrite/llm", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ bullet, role, tense }),
  });
