// The Plotly charts card: skill coverage by category, keyword coverage, section by section.
// The backend builds the figures, this just draws them. plotly.js is ~1 MB, so it's loaded
// with a dynamic import the first time a chart shows up instead of making the whole app slower.
import { useEffect, useRef, useState } from "react";

import { chartSummary, PLOT_CONFIG, prepareFigure } from "../charts";
import type { ChartsReport, PlotlyFigure } from "../types";
import { Card, Empty } from "./ui";

export default function ChartsCard({ charts }: { charts: ChartsReport }) {
  const [active, setActive] = useState(charts.figures[0]?.id);
  const current = charts.figures.find((f) => f.id === active) ?? charts.figures[0];
  if (!current) {
    return (
      <Card title="Charts">
        <Empty>Nothing to chart: the posting doesn't name any skills or keywords we know.</Empty>
      </Card>
    );
  }
  return (
    <Card title="Charts" subtitle="hover a bar for the details">
      {/* one chart at a time, tabs to switch */}
      <div className="mb-3 flex flex-wrap gap-1.5">
        {charts.figures.map((f) => (
          <button
            key={f.id}
            type="button"
            onClick={() => setActive(f.id)}
            className={`rounded-full px-3 py-1 text-sm ${
              f.id === current.id ? "bg-slate-900 text-white" : "bg-slate-100 text-slate-700 hover:bg-slate-200"
            }`}
          >
            {f.title}
          </button>
        ))}
      </div>
      <p className="text-sm text-slate-600">{current.description}</p>
      <p className="mt-1 text-sm font-medium text-slate-800">{chartSummary(current.id, charts)}</p>
      <PlotlyChart key={current.id} figure={current.figure} />
    </Card>
  );
}

function PlotlyChart({ figure }: { figure: PlotlyFigure }) {
  const ref = useRef<HTMLDivElement>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    let cancelled = false;
    let purge: ((el: HTMLElement) => void) | null = null;
    import("plotly.js-basic-dist-min")
      .then(({ default: Plotly }) => {
        if (cancelled) return; // switched tabs before plotly finished loading
        purge = Plotly.purge;
        const { data, layout } = prepareFigure(figure);
        return Plotly.react(el, data, layout, PLOT_CONFIG);
      })
      .catch(() => setFailed(true));
    // clean up plotly's listeners when the chart goes away
    return () => {
      cancelled = true;
      purge?.(el);
    };
  }, [figure]);

  if (failed) return <Empty>Couldn't load the chart library. The numbers are in the cards below.</Empty>;
  return <div ref={ref} className="mt-3 w-full" style={{ minHeight: Number(figure.layout.height) || 300 }} />;
}
