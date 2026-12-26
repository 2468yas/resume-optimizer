// Little building blocks shared by the report sections.
import type { ReactNode } from "react";

import { BAR_CLASSES, formatScore, scoreTone, TONE_CLASSES } from "../format";

export function Card({ title, subtitle, children }: { title: string; subtitle?: ReactNode; children: ReactNode }) {
  return (
    <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
      <h2 className="text-lg font-semibold text-slate-900">{title}</h2>
      {subtitle && <p className="mt-0.5 text-sm text-slate-500">{subtitle}</p>}
      <div className="mt-4">{children}</div>
    </section>
  );
}

// big number + a bar under it, used in the score row at the top of the report
export function ScoreTile({ label, score, hint }: { label: string; score: number | null | undefined; hint?: string }) {
  const tone = scoreTone(score);
  return (
    <div className={`rounded-xl border p-4 ${TONE_CLASSES[tone]}`}>
      <div className="text-xs font-medium uppercase tracking-wide opacity-80">{label}</div>
      <div className="mt-1 text-3xl font-bold tabular-nums">{formatScore(score)}</div>
      <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-white/70">
        <div className={`h-full ${BAR_CLASSES[tone]}`} style={{ width: `${score ?? 0}%` }} />
      </div>
      {hint && <div className="mt-2 text-xs opacity-80">{hint}</div>}
    </div>
  );
}

export function Chip({ children, tone = "slate", title }: { children: ReactNode; tone?: "green" | "red" | "amber" | "slate"; title?: string }) {
  const colors = {
    green: "bg-emerald-50 text-emerald-800 ring-emerald-200",
    red: "bg-rose-50 text-rose-800 ring-rose-200",
    amber: "bg-amber-50 text-amber-800 ring-amber-200",
    slate: "bg-slate-100 text-slate-700 ring-slate-200",
  }[tone];
  return (
    <span title={title} className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-sm ring-1 ${colors}`}>
      {children}
    </span>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return <p className="text-sm italic text-slate-400">{children}</p>;
}
