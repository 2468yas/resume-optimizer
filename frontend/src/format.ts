// Small display helpers, kept out of the components so they're easy to unit test.
import type {
  BulletCheck,
  BulletRewrite,
  BulletsReport,
  CheckStatus,
  DiscoveredSkill,
  Evidence,
  RewriteCompare,
} from "./types";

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

// ---------- the bullet classifier (backend/app/classifier.py) ----------

export interface Badge {
  text: string;
  tone: Tone;
  title: string; // hover text
}

// the strong / weak badge on each bullet, null when the classifier didn't run
export function verdictBadge(bullet: Pick<BulletCheck, "classifier">): Badge | null {
  const v = bullet.classifier;
  if (!v) return null;
  const pct = Math.round(v.strong_prob * 100);
  // "unsure" gets the middle color whichever way it leans, it's basically a coin flip
  const tone: Tone = v.confidence === "unsure" ? "ok" : v.label === "strong" ? "good" : "bad";
  return {
    text: `${v.label} ${pct}%`,
    tone,
    title: `classifier: ${pct}% chance this is a strong bullet (${v.confidence})`,
  };
}

// the "rules disagree" flag: says which side thinks what, null when they agree (or no classifier)
export function disagreement(bullet: Pick<BulletCheck, "classifier" | "rule_score">): string | null {
  const v = bullet.classifier;
  if (!v || v.agrees_with_rules) return null;
  return v.label === "weak"
    ? `the rules give it ${bullet.rule_score}, but it reads weak to the classifier - usually there's no result. What changed because of it?`
    : `the rules only give it ${bullet.rule_score}, but the classifier thinks it's a strong bullet - the rule issues may be minor`;
}

// ---------- bullet rewrites (backend/app/rewrite.py) ----------

export interface TextPart {
  text: string;
  placeholder: boolean; // true = a [bracketed] bit you have to fill in yourself
}

// "Cut latency by [X]%" -> ["Cut latency by ", "[X]", "%"], so the UI can highlight the brackets
export function placeholderParts(text: string): TextPart[] {
  const parts: TextPart[] = [];
  let last = 0;
  for (const m of text.matchAll(/\[[^[\]]+\]/g)) {
    const start = m.index ?? 0;
    if (start > last) parts.push({ text: text.slice(last, start), placeholder: false });
    parts.push({ text: m[0], placeholder: true });
    last = start + m[0].length;
  }
  if (last < text.length) parts.push({ text: text.slice(last), placeholder: false });
  return parts;
}

// the little "45 -> ~85" note next to a rewrite
export function rewriteGain(score: number, rewrite: Pick<BulletRewrite, "score_after" | "placeholders">): string | null {
  if (rewrite.score_after === null) return null;
  const filled = rewrite.placeholders.length ? " once you fill in the brackets" : "";
  return `${score} → ~${rewrite.score_after}${filled}`;
}

// one line above the template-vs-LLM columns: which one the rule checks like better.
// no template text = you'd keep the original, so that's the score to beat
export function llmVerdict(c: Pick<RewriteCompare, "score" | "template" | "llm" | "error">): string {
  if (!c.llm) return `No LLM version: ${c.error ?? "it didn't send back anything usable"}. The template one still works.`;
  const t = c.template.text ? (c.template.score_after ?? c.score) : c.score;
  const l = c.llm.score_after ?? c.score;
  if (l > t) return `The LLM's version scores higher (~${l} vs ~${t})`;
  if (l < t) return `The template scores higher (~${t} vs ~${l}), the LLM's may still read better, your call`;
  return `Same score (~${l}), pick whichever reads better`;
}

// hint under the "Bullet quality" score tile
export function bulletScoreHint(b: Pick<BulletsReport, "classifier">): string {
  const c = b.classifier;
  if (c?.model) {
    const pct = Math.round(c.weight * 100);
    return `${100 - pct}% rules + ${pct}% classifier, doesn't change the match score`;
  }
  if (c?.error) return "rules only (classifier unavailable), doesn't change the match score";
  return "doesn't change the match score";
}
