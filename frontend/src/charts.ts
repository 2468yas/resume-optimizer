// Helpers for drawing the plotly figures the API sends (report.charts.figures).
// Kept apart from the component so they're easy to unit test without a browser.
import type { ChartsReport, PlotlyFigure } from "./types";

// no plotly toolbar, and redraw when the window resizes
export const PLOT_CONFIG = { displayModeBar: false, responsive: true };

// the backend sets a fixed height but no width: let the chart fill its card instead.
// returns a copy so the report object from the API is never mutated (plotly likes to write into it)
export function prepareFigure(figure: PlotlyFigure): PlotlyFigure {
  return {
    data: figure.data.map((trace) => ({ ...trace })),
    layout: { ...figure.layout, autosize: true, width: undefined },
  };
}

// one-line text summary per chart, shown under the tabs (and as the fallback if plotly fails to load)
export function chartSummary(id: string, charts: ChartsReport): string {
  if (id === "skill_categories") {
    const worst = [...charts.skill_categories].sort((a, b) => a.coverage - b.coverage)[0];
    return worst ? `Weakest category: ${worst.label} (${worst.coverage}% covered)` : "";
  }
  if (id === "keywords") {
    const have = charts.keywords.filter((k) => k.on_resume).length;
    return `${have} of the top ${charts.keywords.length} keywords are on your resume`;
  }
  if (id === "sections") {
    // a skill the posting wants that only shows up in the Skills list, never backed up anywhere else
    const elsewhere = new Set(charts.sections.filter((s) => s.section !== "skills").flatMap((s) => s.skills));
    const listOnly = (charts.sections.find((s) => s.section === "skills")?.skills ?? []).filter((s) => !elsewhere.has(s));
    return listOnly.length
      ? `Only in your Skills list (no bullet shows them): ${listOnly.join(", ")}`
      : "Every posting skill you list is backed up somewhere else on the resume";
  }
  return "";
}
