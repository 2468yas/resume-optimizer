// "Other tools the posting mentions": what spaCy found that isn't in the skill list yet.
// Each one gets a "+" so you can add it to your own skill list (pick a category), and then
// the report re-runs so it actually counts toward the score.
import { useState } from "react";

import { addCustomSkill, removeCustomSkill } from "../api";
import { evidenceText, guessCategory } from "../format";
import type { CustomSkillsResponse, DiscoveredSkill, DiscoveryReport } from "../types";
import { Chip } from "./ui";

interface Props {
  discovered: DiscoveryReport;
  roleId: string; // detected / picked role, used for the category guess
  custom: CustomSkillsResponse | null; // null = couldn't load it (old API?), so no add buttons
  onChanged: () => void; // the skill list changed: reload it + re-run the analysis
}

export default function DiscoveredTools({ discovered, roleId, custom, onChanged }: Props) {
  const [adding, setAdding] = useState<string | null>(null); // the term whose "add" form is open
  const [category, setCategory] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const canEdit = !!custom?.editable;

  function openForm(term: string) {
    setAdding(term);
    setCategory(guessCategory(roleId, custom?.categories ?? []));
    setError(null);
  }

  async function run(action: () => Promise<unknown>) {
    setBusy(true);
    setError(null);
    try {
      await action();
      setAdding(null);
      onChanged();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  const chip = (d: DiscoveredSkill, onResume: boolean) => (
    <Chip key={d.term} tone={onResume ? "green" : "slate"} title={evidenceText(d)}>
      {d.term}
      {onResume && <span className="text-xs">✓</span>}
      {canEdit && (
        <button
          type="button"
          onClick={() => openForm(d.term)}
          className="ml-0.5 rounded-full px-1 text-xs font-bold text-sky-700 hover:bg-sky-100"
          title={`add ${d.term} to your skill list so it gets scored`}
          aria-label={`add ${d.term} to your skill list`}
        >
          +
        </button>
      )}
    </Chip>
  );

  return (
    <>
      {discovered.job.length > 0 && (
        <>
          <h3 className="mt-4 text-sm font-semibold text-slate-800">
            Other tools the posting mentions ({discovered.job.length})
          </h3>
          <div className="mt-2 flex flex-wrap gap-1.5">{discovered.job.map((d) => chip(d, d.on_resume))}</div>
          <p className="mt-2 text-xs text-slate-500">
            Not in our skill list yet, so they don't count toward the score. ✓ = on your resume. Hover to see why each one
            looks like a skill{canEdit ? ", hit + to add it to your skill list" : ""}.
          </p>
        </>
      )}
      {discovered.resume.length > 0 && (
        <>
          <p className="mt-2 text-xs text-slate-500">Also on your resume (not in our list):</p>
          <div className="mt-1 flex flex-wrap gap-1.5">{discovered.resume.map((d) => chip(d, true))}</div>
        </>
      )}

      {adding && custom && (
        <form
          className="mt-3 flex flex-wrap items-center gap-2 rounded-lg bg-sky-50 p-2.5 text-sm"
          onSubmit={(e) => {
            e.preventDefault();
            run(() => addCustomSkill(adding, category));
          }}
        >
          <span>
            Add <b>{adding}</b> as
          </span>
          <select
            value={category}
            onChange={(e) => setCategory(e.target.value)}
            className="rounded border border-slate-300 bg-white px-2 py-1"
            aria-label="category"
          >
            {custom.categories.map((c) => (
              <option key={c.id} value={c.id}>
                {c.label}
              </option>
            ))}
          </select>
          <button
            type="submit"
            disabled={busy}
            className="rounded bg-sky-600 px-3 py-1 font-medium text-white hover:bg-sky-700 disabled:opacity-50"
          >
            {busy ? "Adding..." : "Add + re-run"}
          </button>
          <button type="button" onClick={() => setAdding(null)} className="text-slate-500 hover:text-slate-800">
            cancel
          </button>
        </form>
      )}

      {custom && custom.skills.length > 0 && (
        <div className="mt-3 text-xs text-slate-500">
          Your added skills (scored like the built-in ones):
          <div className="mt-1 flex flex-wrap gap-1.5">
            {custom.skills.map((s) => (
              <Chip key={s.skill} tone="green" title={s.aliases.length ? `also: ${s.aliases.join(", ")}` : s.category}>
                {s.skill}
                {canEdit && (
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => run(() => removeCustomSkill(s.skill))}
                    className="ml-0.5 rounded-full px-1 text-xs hover:bg-emerald-100"
                    aria-label={`remove ${s.skill} from your skill list`}
                    title="remove from your skill list"
                  >
                    ×
                  </button>
                )}
              </Chip>
            ))}
          </div>
        </div>
      )}

      {error && <p className="mt-2 text-xs text-rose-700">{error}</p>}
      {discovered.error && <p className="mt-2 text-xs text-amber-700">Skill discovery skipped: {discovered.error}</p>}
    </>
  );
}
