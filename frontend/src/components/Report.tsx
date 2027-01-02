// Right side of the page: everything /analyze sends back, biggest stuff first.
import { useState } from "react";

import { rewriteWithLlm } from "../api";
import {
  bulletScoreHint,
  disagreement,
  formatScore,
  llmVerdict,
  placeholderParts,
  rewriteGain,
  scoreTone,
  STATUS_CLASSES,
  TONE_CLASSES,
  verdictBadge,
} from "../format";
import type { AnalyzeResponse, BulletCheck, BulletRewrite, CustomSkillsResponse, LlmInfo, RewriteCompare } from "../types";
import ChartsCard from "./Charts";
import DiscoveredTools from "./DiscoveredTools";
import { Card, Chip, Empty, ScoreTile } from "./ui";

interface Props {
  report: AnalyzeResponse;
  custom: CustomSkillsResponse | null; // your own skill list, for the "add to skill list" buttons
  onSkillsChanged: () => void;
  llm?: LlmInfo | null; // the server's LLM, if it has one: turns on the "ask the LLM" buttons
}

export default function Report({ report, custom, onSkillsChanged, llm = null }: Props) {
  const { scores, role, bullets, ats, semantic } = report;
  return (
    <div className="space-y-5">
      {/* score row */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
        <ScoreTile label="Overall match" score={scores.overall} hint={semantic ? "70% keywords + 30% semantic" : undefined} />
        <ScoreTile label="Skills" score={scores.skills_coverage} />
        <ScoreTile label="Keywords" score={scores.keyword_coverage} />
        {semantic && <ScoreTile label="Semantic" score={scores.semantic_match} hint={semantic.error ?? undefined} />}
        <ScoreTile label="Bullet quality" score={bullets.score} hint={bulletScoreHint(bullets)} />
        <ScoreTile label="ATS format" score={ats.score} hint="doesn't change the match score" />
      </div>

      <Card
        title={`Role: ${role.label}`}
        subtitle={role.auto_detected ? `detected from the posting, ${role.confidence ?? 0}% sure` : "picked by you"}
      >
        {role.common_skills_missing.length > 0 ? (
          <>
            <p className="text-sm text-slate-600">{role.label} roles usually also want (not in this posting or your resume):</p>
            <div className="mt-2 flex flex-wrap gap-1.5">
              {role.common_skills_missing.map((s) => (
                <Chip key={s} tone="amber">{s}</Chip>
              ))}
            </div>
          </>
        ) : (
          <Empty>Nothing extra this kind of role usually asks for.</Empty>
        )}
        {role.auto_detected && role.candidates.length > 1 && (
          <p className="mt-3 text-xs text-slate-500">
            Runner-up: {role.candidates.slice(1, 3).map((c) => `${c.label} ${c.score}%`).join(", ")}
          </p>
        )}
      </Card>

      <Card title="Suggestions" subtitle="most important first">
        {report.suggestions.length ? (
          <ol className="list-decimal space-y-1.5 pl-5 text-sm text-slate-700">
            {report.suggestions.map((s, i) => (
              <li key={i}>{s}</li>
            ))}
          </ol>
        ) : (
          <Empty>No suggestions, nice.</Empty>
        )}
      </Card>

      <ChartsCard charts={report.charts} />
      <SkillsAndKeywords report={report} custom={custom} onSkillsChanged={onSkillsChanged} />
      {semantic && <SemanticCard report={report} />}
      <BulletsCard report={report} llm={llm} />
      <AtsCard report={report} />
    </div>
  );
}

function SkillsAndKeywords({ report, custom, onSkillsChanged }: Props) {
  const { skills, keywords, sections, discovered } = report;
  return (
    <Card title="Skills & keywords">
      <h3 className="text-sm font-semibold text-slate-800">Missing skills ({skills.missing.length})</h3>
      <div className="mt-2 flex flex-wrap gap-1.5">
        {skills.missing.length ? (
          skills.missing.map((s) => (
            <Chip key={s.skill} tone="red" title={`${s.category}, posting mentions it ${s.job_mentions}x`}>
              {s.skill}
              {s.job_mentions > 1 && <span className="opacity-60">{s.job_mentions}x</span>}
            </Chip>
          ))
        ) : (
          <Empty>You show every skill the posting names.</Empty>
        )}
      </div>

      <h3 className="mt-4 text-sm font-semibold text-slate-800">Skills you have that they want ({skills.matched.length})</h3>
      <div className="mt-2 flex flex-wrap gap-1.5">
        {skills.matched.length ? (
          skills.matched.map((s) => (
            <Chip key={s.skill} tone={s.synonym ? "amber" : "green"} title={s.tip ?? s.category}>
              {s.skill}
              {s.synonym && <span className="text-xs">(reword)</span>}
            </Chip>
          ))
        ) : (
          <Empty>None of the posting's skills show up on the resume yet.</Empty>
        )}
      </div>
      {skills.matched.some((s) => s.synonym) && (
        <p className="mt-2 text-xs text-slate-500">"reword" = same skill, different wording. Hover for the posting's wording.</p>
      )}

      {/* spaCy found these in the posting but they're not in our skill list yet, so they're not scored.
          each one can be added to your own skill list from here */}
      <DiscoveredTools discovered={discovered} roleId={report.role.id} custom={custom} onChanged={onSkillsChanged} />

      <h3 className="mt-4 text-sm font-semibold text-slate-800">Missing keywords (most important first)</h3>
      <div className="mt-2 flex flex-wrap gap-1.5">
        {keywords.missing.length ? (
          keywords.missing.slice(0, 15).map((k) => (
            <Chip key={k.keyword} title={`importance ${k.importance}`}>{k.keyword}</Chip>
          ))
        ) : (
          <Empty>No important keywords missing.</Empty>
        )}
      </div>

      {sections.missing_expected.length > 0 && (
        <p className="mt-4 text-sm text-slate-600">
          Sections a resume usually has that yours doesn't: <b>{sections.missing_expected.join(", ")}</b>
        </p>
      )}
    </Card>
  );
}

function SemanticCard({ report }: { report: AnalyzeResponse }) {
  const sem = report.semantic!;
  if (sem.error) {
    return (
      <Card title="Semantic matching">
        <p className="text-sm text-amber-700">Couldn't run it: {sem.error}. The keyword report above still works.</p>
      </Card>
    );
  }
  return (
    <Card title="Semantic matching" subtitle={`${sem.covered} of ${sem.total} requirements have a close bullet`}>
      <h3 className="text-sm font-semibold text-slate-800">Weak spots (nothing on your resume really covers these)</h3>
      {sem.weak_spots.length ? (
        <ul className="mt-2 space-y-2 text-sm">
          {sem.weak_spots.map((m) => (
            <li key={m.requirement} className="rounded-lg bg-slate-50 p-2.5">
              <div className="font-medium text-slate-800">{m.requirement}</div>
              <div className="mt-0.5 text-slate-500">closest: "{m.best_bullet}" ({m.score.toFixed(2)})</div>
            </li>
          ))}
        </ul>
      ) : (
        <Empty>No weak spots.</Empty>
      )}
    </Card>
  );
}

const VERB_LABEL: Record<BulletCheck["verb_strength"], string> = {
  strong: "strong verb",
  ok: "ok verb",
  weak: "weak verb",
  none: "no verb",
};

function BulletsCard({ report, llm }: { report: AnalyzeResponse; llm: LlmInfo | null }) {
  const b = report.bullets;
  // worst bullets first is way more useful than resume order when there are a lot of them
  const [worstFirst, setWorstFirst] = useState(true);
  // just the bullets where the rules and the classifier disagree, those are the interesting ones
  const [onlyDisagree, setOnlyDisagree] = useState(false);
  const clf = b.classifier;
  const shown = onlyDisagree ? b.bullets.filter((x) => disagreement(x)) : b.bullets;
  const list = worstFirst ? [...shown].sort((x, y) => x.score - y.score) : shown;
  return (
    <Card
      title="Bullet quality"
      subtitle={`${b.total} bullets, ${b.strong_starts} start with a strong verb, ${b.with_metrics} have a number`}
    >
      {clf?.model && (
        <p className="mb-3 text-sm text-slate-600">
          Classifier ({clf.model.source}, learned from {clf.model.examples} labeled bullets): <b>{clf.strong}</b> strong,{" "}
          <b>{clf.weak}</b> weak, <b>{clf.disagreements}</b> where it disagrees with the rule checks.
        </p>
      )}
      {clf?.error && <p className="mb-3 text-sm text-amber-700">Classifier didn't run, scores are rules only: {clf.error}</p>}
      {b.tips.length > 0 && (
        <ul className="mb-3 list-disc space-y-1 pl-5 text-sm text-slate-700">
          {b.tips.map((t, i) => (
            <li key={i}>{t}</li>
          ))}
        </ul>
      )}
      <p className="mb-3 text-xs text-slate-500">Metric ideas: {b.metric_ideas}</p>
      {b.bullets.length > 1 && (
        <div className="mb-2 flex flex-wrap gap-4 text-xs text-slate-600">
          <label className="flex items-center gap-2">
            <input type="checkbox" checked={worstFirst} onChange={(e) => setWorstFirst(e.target.checked)} />
            worst first
          </label>
          {clf?.model && clf.disagreements > 0 && (
            <label className="flex items-center gap-2">
              <input type="checkbox" checked={onlyDisagree} onChange={(e) => setOnlyDisagree(e.target.checked)} />
              only where the rules disagree ({clf.disagreements})
            </label>
          )}
        </div>
      )}
      {list.length ? (
        <ul className="space-y-2">
          {list.map((bullet, i) => {
            const badge = verdictBadge(bullet);
            const disagree = disagreement(bullet);
            return (
              <li key={i} className="rounded-lg border border-slate-200 p-3">
                <div className="flex items-start gap-3">
                  <span
                    title={bullet.classifier ? `rules ${bullet.rule_score}, blended with the classifier` : undefined}
                    className={`shrink-0 rounded-md border px-1.5 py-0.5 text-xs font-bold tabular-nums ${TONE_CLASSES[scoreTone(bullet.score)]}`}
                  >
                    {formatScore(bullet.score)}
                  </span>
                  <div className="min-w-0 text-sm">
                    <p className="text-slate-800">{bullet.text}</p>
                    <div className="mt-1 flex flex-wrap items-center gap-1.5 text-xs text-slate-400">
                      {badge && (
                        <span title={badge.title} className={`rounded border px-1.5 py-px font-semibold ${TONE_CLASSES[badge.tone]}`}>
                          {badge.text}
                        </span>
                      )}
                      {disagree && (
                        <span title={disagree} className="rounded bg-violet-100 px-1.5 py-px font-semibold text-violet-800">
                          rules disagree
                        </span>
                      )}
                      <span>
                        {bullet.entry || bullet.section} · {VERB_LABEL[bullet.verb_strength]}
                        {bullet.has_metric ? " · has a number" : ""}
                      </span>
                    </div>
                    {disagree && <p className="mt-1 text-xs text-violet-700">→ {disagree}</p>}
                    {bullet.issues.length > 0 && (
                      <ul className="mt-1.5 space-y-0.5 text-xs text-rose-700">
                        {bullet.issues.map((issue) => (
                          <li key={issue.code}>→ {issue.message}</li>
                        ))}
                      </ul>
                    )}
                    {bullet.rewrite && (
                      <RewriteBox
                        bullet={bullet.text}
                        role={report.role.id}
                        ruleScore={bullet.rule_score}
                        rewrite={bullet.rewrite}
                        llm={llm}
                      />
                    )}
                  </div>
                </div>
              </li>
            );
          })}
        </ul>
      ) : (
        <Empty>{onlyDisagree ? "No disagreements." : "No bullets found under Experience / Projects."}</Empty>
      )}
    </Card>
  );
}

// the rewrite text with the [placeholders] highlighted
function RewriteText({ text }: { text: string }) {
  return (
    <p className="min-w-0 flex-1 text-sm text-slate-800">
      {placeholderParts(text).map((p, i) =>
        p.placeholder ? (
          <mark key={i} title="fill this in with the real info (or drop it)" className="rounded bg-amber-200 px-0.5 text-amber-900">
            {p.text}
          </mark>
        ) : (
          <span key={i}>{p.text}</span>
        ),
      )}
    </p>
  );
}

function CopyButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);
  async function copy() {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // clipboard blocked (http, old browser...) - the text is right there to select by hand
    }
  }
  return (
    <button
      type="button"
      onClick={copy}
      className="shrink-0 rounded border border-sky-300 bg-white px-1.5 py-0.5 font-medium text-sky-800 hover:bg-sky-100"
    >
      {copied ? "copied" : "copy"}
    </button>
  );
}

interface RewriteBoxProps {
  bullet: string; // the original, sent to the LLM
  role: string; // report.role.id, picks the verbs / metrics in the prompt
  ruleScore: number;
  rewrite: BulletRewrite;
  llm: LlmInfo | null;
}

// "Try:" box under a weak bullet: the suggested rewrite with the [placeholders] highlighted,
// a copy button, what changed, and a few other verbs that fit the role.
// when the server has an LLM, an "ask the LLM" button puts its version next to the template one
function RewriteBox({ bullet, role, ruleScore, rewrite, llm }: RewriteBoxProps) {
  const [open, setOpen] = useState(false);
  const [asking, setAsking] = useState(false);
  const [compare, setCompare] = useState<RewriteCompare | null>(null);
  const [askError, setAskError] = useState<string | null>(null);
  const gain = rewriteGain(ruleScore, rewrite);
  // the analyze report can already hold an LLM rewrite (cli --llm style), no point asking again then
  const canAsk = Boolean(llm?.enabled) && rewrite.source === "template";

  async function ask() {
    setAsking(true);
    setAskError(null);
    try {
      setCompare(await rewriteWithLlm(bullet, role, rewrite.tense));
    } catch (e) {
      setAskError(e instanceof Error ? e.message : String(e));
    } finally {
      setAsking(false);
    }
  }

  return (
    <div className="mt-2 rounded-md border border-sky-200 bg-sky-50 p-2.5 text-xs">
      {compare ? (
        <LlmCompare ruleScore={ruleScore} compare={compare} model={llm?.model ?? null} />
      ) : rewrite.text ? (
        <>
          <div className="flex items-start gap-2">
            <span className="shrink-0 font-semibold text-sky-800">Try:</span>
            <RewriteText text={rewrite.text} />
            <CopyButton text={rewrite.text} />
          </div>
          <div className="mt-1 flex flex-wrap gap-x-3 text-slate-500">
            {gain && <span>{gain}</span>}
            {rewrite.source === "llm" && <span>written by the LLM</span>}
            {rewrite.changes.length > 0 && (
              <button type="button" className="text-sky-700 underline" onClick={() => setOpen(!open)}>
                {open ? "hide" : "what changed"}
              </button>
            )}
          </div>
        </>
      ) : (
        <p className="text-slate-600">{rewrite.changes[0] ?? "No template rewrite for this one."}</p>
      )}
      {open && !compare && (
        <ul className="mt-1 list-disc space-y-0.5 pl-4 text-slate-600">
          {rewrite.changes.map((c, i) => (
            <li key={i}>{c}</li>
          ))}
        </ul>
      )}
      {rewrite.alt_verbs.length > 0 && <p className="mt-1 text-slate-500">or start with: {rewrite.alt_verbs.join(", ")}</p>}
      {canAsk && (
        <div className="mt-1.5 flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={ask}
            disabled={asking}
            className="rounded border border-violet-300 bg-white px-2 py-0.5 font-medium text-violet-800 hover:bg-violet-50 disabled:opacity-50"
          >
            {asking ? "asking the LLM..." : compare ? "ask again" : "ask the LLM"}
          </button>
          {compare && (
            <button type="button" className="text-sky-700 underline" onClick={() => setCompare(null)}>
              back to just the template
            </button>
          )}
          {askError && <span className="text-rose-700">{askError}</span>}
        </div>
      )}
    </div>
  );
}

// template vs LLM, side by side (stacked on small screens)
function LlmCompare({ ruleScore, compare, model }: { ruleScore: number; compare: RewriteCompare; model: string | null }) {
  const columns: { label: string; rw: BulletRewrite | null; empty: string }[] = [
    { label: "Template", rw: compare.template, empty: compare.template.changes[0] ?? "the templates had nothing to change" },
    { label: model ? `LLM (${model})` : "LLM", rw: compare.llm, empty: compare.error ?? "no usable answer" },
  ];
  return (
    <div>
      <p className="mb-2 font-medium text-slate-700">{llmVerdict(compare)}</p>
      <div className="grid gap-2 sm:grid-cols-2">
        {columns.map(({ label, rw, empty }) => {
          const gain = rw ? rewriteGain(ruleScore, rw) : null;
          return (
            <div key={label} className="rounded border border-sky-200 bg-white p-2">
              <div className="mb-1 font-semibold text-sky-800">{label}</div>
              {rw?.text ? (
                <>
                  <div className="flex items-start gap-2">
                    <RewriteText text={rw.text} />
                    <CopyButton text={rw.text} />
                  </div>
                  {gain && <p className="mt-1 text-slate-500">{gain}</p>}
                </>
              ) : (
                <p className="text-slate-500">{empty}</p>
              )}
            </div>
          );
        })}
      </div>
      {compare.llm && <p className="mt-1.5 text-slate-500">Check the LLM's version only says what you actually did.</p>}
    </div>
  );
}

function AtsCard({ report }: { report: AnalyzeResponse }) {
  const a = report.ats;
  const pages = `${a.pages} page${a.pages === 1 ? "" : "s"}${a.pages_estimated ? " (estimated)" : ""}`;
  return (
    <Card title="ATS format checks" subtitle={`${a.file_type.toUpperCase()}, ${pages}`}>
      <ul className="divide-y divide-slate-100">
        {a.checks.map((c) => (
          <li key={c.id} className="flex items-start gap-3 py-2 text-sm">
            <span className={`w-12 shrink-0 rounded px-1.5 py-0.5 text-center text-xs font-semibold uppercase ${STATUS_CLASSES[c.status]}`}>
              {c.status}
            </span>
            <div>
              <div className="font-medium text-slate-800">{c.label}</div>
              <div className="text-slate-500">{c.message}</div>
            </div>
          </li>
        ))}
      </ul>
      {a.unusual_headers.length > 0 && (
        <p className="mt-3 text-sm text-slate-600">
          Rename:{" "}
          {a.unusual_headers.map((h) => `"${h.header}" → ${h.suggestion}`).join(", ")}
        </p>
      )}
    </Card>
  );
}
