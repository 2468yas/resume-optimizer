import { describe, expect, it } from "vitest";

import { chartSummary, prepareFigure } from "./charts";
import type { ChartsReport } from "./types";

const charts: ChartsReport = {
  skill_categories: [
    { category: "backend", label: "Backend", coverage: 60, job_mentions: 5, matched_mentions: 3, matched: ["Kafka"], missing: ["gRPC"] },
    { category: "ml", label: "ML / AI", coverage: 0, job_mentions: 2, matched_mentions: 0, matched: [], missing: ["PyTorch"] },
  ],
  keywords: [
    { keyword: "payments", importance: 0.9, resume_mentions: 2, on_resume: true },
    { keyword: "latency", importance: 0.5, resume_mentions: 0, on_resume: false },
    { keyword: "scale", importance: 0.3, resume_mentions: 0, on_resume: false },
  ],
  sections: [
    { section: "skills", label: "Skills", words: 12, bullets: 0, bullet_score: null, skills: ["Python", "Kafka", "Docker"], keywords: [] },
    { section: "experience", label: "Experience", words: 80, bullets: 4, bullet_score: 75, skills: ["Python"], keywords: ["payments"] },
    { section: "projects", label: "Projects", words: 40, bullets: 2, bullet_score: 60, skills: ["Docker"], keywords: [] },
  ],
  figures: [],
};

describe("prepareFigure", () => {
  it("makes the chart fill its card without touching the original", () => {
    const fig = { data: [{ type: "bar", x: [1] }], layout: { height: 300, width: 500 } };
    const out = prepareFigure(fig);
    expect(out.layout.autosize).toBe(true);
    expect(out.layout.width).toBeUndefined();
    expect(out.layout.height).toBe(300);
    expect(fig.layout.width).toBe(500); // original untouched
    expect(out.data[0]).not.toBe(fig.data[0]);
  });
});

describe("chartSummary", () => {
  it("names the weakest skill category", () => {
    expect(chartSummary("skill_categories", charts)).toBe("Weakest category: ML / AI (0% covered)");
  });
  it("counts keywords on the resume", () => {
    expect(chartSummary("keywords", charts)).toBe("1 of the top 3 keywords are on your resume");
  });
  it("flags skills that only show up in the Skills list", () => {
    expect(chartSummary("sections", charts)).toBe("Only in your Skills list (no bullet shows them): Kafka");
  });
  it("is happy when every listed skill is backed up", () => {
    const backed = { ...charts, sections: charts.sections.filter((s) => s.section !== "projects").map((s) =>
      s.section === "experience" ? { ...s, skills: ["Python", "Kafka", "Docker"] } : s) };
    expect(chartSummary("sections", backed)).toMatch(/backed up/);
  });
  it("returns nothing for an unknown chart", () => {
    expect(chartSummary("nope", charts)).toBe("");
  });
});
