// Small display helpers, kept out of the components so they're easy to unit test.
import type { CheckStatus, DiscoveredSkill, Evidence } from "./types";

export const RESUME_EXTENSIONS = [".pdf", ".docx", ".txt"]; // same as backend/app/parsing.py SUPPORTED
export const MAX_UPLOAD_BYTES = 5 * 1024 * 1024; // same 5 MB limit as the API

export type Tone = "good" | "ok" | "bad" | "none";

// one color scale for every 0-100 score on the page
export function scoreTone(score: number | null | undefined): Tone {
  if (score === null || score === undefined) return "none";
  if (score >= 70) return "good";
  if (score >= 40) return "ok";
  return "bad";
}

export const TONE_CLASSES: Record<Tone, string> = {
  good: "text-emerald-700 bg-emerald-50 border-emerald-200",
  ok: "text-amber-700 bg-amber-50 border-amber-200",
  bad: "text-rose-700 bg-rose-50 border-rose-200",
  none: "text-slate-500 bg-slate-50 border-slate-200",
};

export const BAR_CLASSES: Record<Tone, string> = {
  good: "bg-emerald-500",
  ok: "bg-amber-500",
  bad: "bg-rose-500",
  none: "bg-slate-300",
};

export function formatScore(score: number | null | undefined): string {
  return score === null || score === undefined ? "n/a" : `${score}%`;
}

export const STATUS_CLASSES: Record<CheckStatus, string> = {
  pass: "bg-emerald-100 text-emerald-800",
  warn: "bg-amber-100 text-amber-800",
  fail: "bg-rose-100 text-rose-800",
  skip: "bg-slate-100 text-slate-600",
};

// checks the form before we bother the API, returns an error message or null if it's good to go
export function validateInput(opts: {
  jobText: string;
  resumeText: string;
  resumeFile: File | null;
}): string | null {
  if (!opts.jobText.trim()) return "paste a job posting (or load a sample one)";
  if (opts.resumeFile) {
    const name = opts.resumeFile.name.toLowerCase();
    if (!RESUME_EXTENSIONS.some((ext) => name.endsWith(ext))) {
      return `resume has to be ${RESUME_EXTENSIONS.join(", ")}`;
    }
    if (opts.resumeFile.size > MAX_UPLOAD_BYTES) return "resume file is too big (max 5 MB)";
    if (opts.resumeFile.size === 0) return "resume file is empty";
    return null;
  }
  if (!opts.resumeText.trim()) return "upload a resume or paste it as text";
  return null;
}

// "fullstack" -> "Full-Stack" style lookups fall back to the raw id if the roles haven't loaded
export function roleLabel(id: string, roles: { id: string; label: string }[]): string {
  return roles.find((r) => r.id === id)?.label ?? id;
}

// plain-English reasons for a discovered skill, shown when you hover its chip
const EVIDENCE_TEXT: Record<Evidence, string> = {
  list: "listed next to known skills",
  cue: 'comes after "experience with", "using", ...',
  shape: "looks like a tool name",
  noun_phrase: "spaCy parsed it as a noun phrase",
};

export function evidenceText(d: Pick<DiscoveredSkill, "evidence" | "context">): string {
  const why = d.evidence.map((e) => EVIDENCE_TEXT[e] ?? e).join(", ");
  return `${why}\n"${d.context}"`;
}

// best first guess for the "add to skill list" category dropdown: whatever kind of role the
// posting is for (a tool in an ML posting is probably an ML tool). you can still change it
const ROLE_CATEGORY: Record<string, string> = {
  backend: "backend",
  frontend: "frontend",
  fullstack: "backend",
  ml: "ml",
  data: "data",
  systems: "systems",
};

export function guessCategory(roleId: string, categories: { id: string }[]): string {
  const ids = categories.map((c) => c.id);
  const guess = ROLE_CATEGORY[roleId];
  if (guess && ids.includes(guess)) return guess;
  return ids.includes("tools") ? "tools" : (ids[0] ?? "tools");
}
