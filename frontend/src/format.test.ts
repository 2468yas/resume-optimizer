import { describe, expect, it } from "vitest";

import { buildAnalyzeForm, errorMessage } from "./api";
import { evidenceText, formatScore, guessCategory, roleLabel, scoreTone, validateInput } from "./format";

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
