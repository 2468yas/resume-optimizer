import { describe, expect, it } from "vitest";

import { buildAnalyzeForm, errorMessage } from "./api";
import {
  bulletScoreHint,
  disagreement,
  evidenceText,
  formatScore,
  guessCategory,
  llmVerdict,
  placeholderParts,
  rewriteGain,
  roleLabel,
  scoreTone,
  validateInput,
  verdictBadge,
} from "./format";
import type { BulletRewrite, BulletVerdict } from "./types";

const file = (name: string, size = 10) => new File(["x".repeat(size)], name);

describe("scoreTone", () => {
  it("buckets scores into good / ok / bad", () => {
    expect(scoreTone(85)).toBe("good");
    expect(scoreTone(70)).toBe("good");
    expect(scoreTone(55)).toBe("ok");
    expect(scoreTone(12)).toBe("bad");
  });
  it("treats a missing score as none", () => {
    expect(scoreTone(null)).toBe("none");
    expect(scoreTone(undefined)).toBe("none");
  });
});

describe("formatScore", () => {
  it("shows a percent or n/a", () => {
    expect(formatScore(42)).toBe("42%");
    expect(formatScore(0)).toBe("0%");
    expect(formatScore(null)).toBe("n/a");
  });
});

describe("validateInput", () => {
  it("needs a job posting", () => {
    expect(validateInput({ jobText: "  ", resumeText: "hi", resumeFile: null })).toMatch(/job posting/);
  });
  it("needs a resume", () => {
    expect(validateInput({ jobText: "job", resumeText: "", resumeFile: null })).toMatch(/resume/);
  });
  it("accepts pasted text or a supported file", () => {
    expect(validateInput({ jobText: "job", resumeText: "resume", resumeFile: null })).toBeNull();
    expect(validateInput({ jobText: "job", resumeText: "", resumeFile: file("cv.PDF") })).toBeNull();
  });
  it("rejects unsupported, empty and oversized files", () => {
    expect(validateInput({ jobText: "job", resumeText: "", resumeFile: file("cv.png") })).toMatch(/\.pdf/);
    expect(validateInput({ jobText: "job", resumeText: "", resumeFile: file("cv.txt", 0) })).toMatch(/empty/);
    const big = file("cv.pdf", 5 * 1024 * 1024 + 1);
    expect(validateInput({ jobText: "job", resumeText: "", resumeFile: big })).toMatch(/too big/);
  });
});

describe("buildAnalyzeForm", () => {
  it("sends pasted text when there's no file", () => {
    const form = buildAnalyzeForm({ jobText: "job", resumeText: "resume", role: "auto", semantic: false });
    expect(form.get("job_text")).toBe("job");
    expect(form.get("resume_text")).toBe("resume");
    expect(form.get("resume")).toBeNull();
    expect(form.get("role")).toBe("auto");
    expect(form.get("semantic")).toBe("false");
  });
  it("sends the file instead of the text when both are there", () => {
    const form = buildAnalyzeForm({
      jobText: "job", resumeText: "ignored", resumeFile: file("cv.pdf"), role: "ml", semantic: true,
    });
    expect((form.get("resume") as File).name).toBe("cv.pdf");
    expect(form.get("resume_text")).toBeNull();
    expect(form.get("semantic")).toBe("true");
  });
});

describe("errorMessage", () => {
  it("passes through our own API errors", () => {
    expect(errorMessage(415, { detail: "unsupported file type" })).toBe("unsupported file type");
  });
  it("flattens pydantic validation errors", () => {
    const body = { detail: [{ loc: ["body", "job_text"], msg: "Field required" }] };
    expect(errorMessage(422, body)).toBe("job_text: Field required");
  });
  it("explains network failures and unknown errors", () => {
    expect(errorMessage(0, null)).toMatch(/backend running/);
    expect(errorMessage(500, null)).toBe("request failed (HTTP 500)");
  });
});

describe("roleLabel", () => {
  it("looks up the label and falls back to the id", () => {
    const roles = [{ id: "ml", label: "ML/AI" }];
    expect(roleLabel("ml", roles)).toBe("ML/AI");
    expect(roleLabel("data", roles)).toBe("data");
  });
});

describe("evidenceText", () => {
  it("spells out why something looks like a skill, plus where it was found", () => {
    const text = evidenceText({ evidence: ["cue", "shape"], context: "Experience with ClickHouse" });
    expect(text).toContain("looks like a tool name");
    expect(text).toContain('"experience with"');
    expect(text.endsWith('"Experience with ClickHouse"')).toBe(true);
  });
});

describe("guessCategory", () => {
  const cats = ["backend", "data", "frontend", "ml", "systems", "tools"].map((id) => ({ id }));
  it("follows the role, for every role type", () => {
    expect(guessCategory("backend", cats)).toBe("backend");
    expect(guessCategory("frontend", cats)).toBe("frontend");
    expect(guessCategory("fullstack", cats)).toBe("backend");
    expect(guessCategory("ml", cats)).toBe("ml");
    expect(guessCategory("data", cats)).toBe("data");
    expect(guessCategory("systems", cats)).toBe("systems");
  });
  it("falls back to tools, then the first category", () => {
    expect(guessCategory("general", cats)).toBe("tools");
    expect(guessCategory("general", [{ id: "language" }])).toBe("language");
    expect(guessCategory("ml", [])).toBe("tools");
  });
});

const verdict = (v: Partial<BulletVerdict>): BulletVerdict => ({
  label: "strong",
  strong_prob: 0.92,
  confidence: "sure",
  agrees_with_rules: true,
  ...v,
});

describe("verdictBadge", () => {
  it("shows the label + P(strong) in the right color", () => {
    expect(verdictBadge({ classifier: verdict({}) })).toMatchObject({ text: "strong 92%", tone: "good" });
    const weak = verdictBadge({ classifier: verdict({ label: "weak", strong_prob: 0.081 }) });
    expect(weak).toMatchObject({ text: "weak 8%", tone: "bad" });
    expect(weak?.title).toContain("8% chance");
  });
  it("unsure is amber whichever way it leans", () => {
    expect(verdictBadge({ classifier: verdict({ strong_prob: 0.55, confidence: "unsure" }) })?.tone).toBe("ok");
    expect(verdictBadge({ classifier: verdict({ label: "weak", strong_prob: 0.45, confidence: "unsure" }) })?.tone).toBe("ok");
  });
  it("is null when the classifier didn't run", () => {
    expect(verdictBadge({ classifier: null })).toBeNull();
    expect(verdictBadge({})).toBeNull();
  });
});

describe("disagreement", () => {
  it("is null when the rules and the classifier agree", () => {
    expect(disagreement({ classifier: verdict({}), rule_score: 90 })).toBeNull();
    expect(disagreement({ classifier: null, rule_score: 90 })).toBeNull();
  });
  it("explains a hollow bullet the rules like", () => {
    const msg = disagreement({ classifier: verdict({ label: "weak", strong_prob: 0.1, agrees_with_rules: false }), rule_score: 100 });
    expect(msg).toContain("the rules give it 100");
    expect(msg).toContain("reads weak");
  });
  it("explains a strong bullet the rules don't like", () => {
    const msg = disagreement({ classifier: verdict({ agrees_with_rules: false }), rule_score: 60 });
    expect(msg).toContain("only give it 60");
  });
});

describe("bulletScoreHint", () => {
  it("says how the score is blended", () => {
    const c = { strong: 3, weak: 2, disagreements: 1, weight: 0.4, model: { source: "trained on the fly", examples: 320 } };
    expect(bulletScoreHint({ classifier: c })).toMatch(/^60% rules \+ 40% classifier/);
  });
  it("falls back to rules only", () => {
    const c = { strong: 0, weak: 0, disagreements: 0, weight: 0.4, model: null, error: "no torch" };
    expect(bulletScoreHint({ classifier: c })).toMatch(/^rules only/);
    expect(bulletScoreHint({ classifier: null })).toBe("doesn't change the match score");
  });
});

describe("placeholderParts", () => {
  it("splits out the [bracketed] bits to fill in", () => {
    expect(placeholderParts("Cut p99 latency by [X]% for [N] users")).toEqual([
      { text: "Cut p99 latency by ", placeholder: false },
      { text: "[X]", placeholder: true },
      { text: "% for ", placeholder: false },
      { text: "[N]", placeholder: true },
      { text: " users", placeholder: false },
    ]);
  });
  it("handles multi-word placeholders and text with none", () => {
    expect(placeholderParts("[how / with what]")).toEqual([{ text: "[how / with what]", placeholder: true }]);
    expect(placeholderParts("Built a scraper")).toEqual([{ text: "Built a scraper", placeholder: false }]);
    expect(placeholderParts("")).toEqual([]);
  });
});

describe("rewriteGain", () => {
  it("shows old score -> new score, and mentions the brackets when there are some", () => {
    expect(rewriteGain(45, { score_after: 85, placeholders: ["[N]"] })).toBe("45 → ~85 once you fill in the brackets");
    expect(rewriteGain(90, { score_after: 100, placeholders: [] })).toBe("90 → ~100");
  });
  it("says nothing when there's no rewrite text to score", () => {
    expect(rewriteGain(45, { score_after: null, placeholders: [] })).toBeNull();
  });
});

describe("llmVerdict", () => {
  const rw = (text: string | null, score_after: number | null, source: "template" | "llm"): BulletRewrite => ({
    text,
    score_after,
    source,
    changes: [],
    placeholders: [],
    alt_verbs: [],
    tense: "past",
  });
  it("says which version the rule checks like better", () => {
    const base = { score: 40, error: null };
    expect(llmVerdict({ ...base, template: rw("a", 80, "template"), llm: rw("b", 95, "llm") })).toContain("LLM's version scores higher (~95 vs ~80)");
    expect(llmVerdict({ ...base, template: rw("a", 95, "template"), llm: rw("b", 80, "llm") })).toContain("template scores higher");
    expect(llmVerdict({ ...base, template: rw("a", 90, "template"), llm: rw("b", 90, "llm") })).toContain("Same score");
  });
  it("compares against the original when the templates had nothing", () => {
    const c = { score: 60, error: null, template: rw(null, null, "template"), llm: rw("b", 85, "llm") };
    expect(llmVerdict(c)).toContain("~85 vs ~60");
  });
  it("passes the server's reason through when there's no LLM version", () => {
    const c = { score: 40, error: "the LLM added a number that isn't in your bullet", template: rw("a", 80, "template"), llm: null };
    expect(llmVerdict(c)).toContain("added a number");
  });
});
