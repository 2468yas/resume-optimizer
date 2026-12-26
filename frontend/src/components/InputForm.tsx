// Left side of the page: resume (upload or paste), job posting, role + semantic options.
import { useState } from "react";

import { RESUME_EXTENSIONS } from "../format";
import type { RolePresetInfo, SamplesResponse } from "../types";

export interface FormState {
  resumeMode: "upload" | "paste";
  resumeFile: File | null;
  resumeText: string;
  jobText: string;
  role: string;
  semantic: boolean;
}

export const EMPTY_FORM: FormState = {
  resumeMode: "upload",
  resumeFile: null,
  resumeText: "",
  jobText: "",
  role: "auto",
  semantic: false,
};

interface Props {
  form: FormState;
  setForm: (f: FormState) => void;
  roles: RolePresetInfo[];
  samples: SamplesResponse | null;
  loading: boolean;
  error: string | null;
  onSubmit: () => void;
}

export default function InputForm({ form, setForm, roles, samples, loading, error, onSubmit }: Props) {
  const [dragging, setDragging] = useState(false);
  const update = (patch: Partial<FormState>) => setForm({ ...form, ...patch });

  const tab = (mode: FormState["resumeMode"], label: string) => (
    <button
      type="button"
      onClick={() => update({ resumeMode: mode })}
      className={`rounded-md px-3 py-1 text-sm font-medium ${
        form.resumeMode === mode ? "bg-white text-slate-900 shadow-sm" : "text-slate-500 hover:text-slate-800"
      }`}
    >
      {label}
    </button>
  );

  return (
    <form
      className="space-y-5 rounded-xl border border-slate-200 bg-white p-5 shadow-sm"
      onSubmit={(e) => {
        e.preventDefault();
        onSubmit();
      }}
    >
      {/* resume: upload a file (gets the ATS layout checks) or paste text */}
      <div>
        <div className="flex items-center justify-between">
          <label className="font-semibold text-slate-900">Resume</label>
          <div className="flex gap-1 rounded-lg bg-slate-100 p-0.5">
            {tab("upload", "Upload")}
            {tab("paste", "Paste text")}
          </div>
        </div>

        {form.resumeMode === "upload" ? (
          <label
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragging(false);
              const file = e.dataTransfer.files[0];
              if (file) update({ resumeFile: file });
            }}
            className={`mt-2 flex cursor-pointer flex-col items-center justify-center rounded-lg border-2 border-dashed px-4 py-8 text-center text-sm ${
              dragging ? "border-indigo-400 bg-indigo-50" : "border-slate-300 hover:border-slate-400"
            }`}
          >
            <input
              type="file"
              className="sr-only"
              accept={RESUME_EXTENSIONS.join(",")}
              onChange={(e) => update({ resumeFile: e.target.files?.[0] ?? null })}
            />
            {form.resumeFile ? (
              <>
                <span className="font-medium text-slate-900">{form.resumeFile.name}</span>
                <span className="text-slate-500">{(form.resumeFile.size / 1024).toFixed(0)} KB, click to swap it</span>
              </>
            ) : (
              <>
                <span className="font-medium text-slate-700">Drop your resume here or click to pick it</span>
                <span className="text-slate-500">PDF, DOCX or TXT, max 5 MB. PDF/DOCX also get the layout checks</span>
              </>
            )}
          </label>
        ) : (
          <textarea
            value={form.resumeText}
            onChange={(e) => update({ resumeText: e.target.value })}
            rows={10}
            placeholder="Paste your resume as plain text"
            className="mt-2 w-full rounded-lg border border-slate-300 p-3 font-mono text-sm focus:border-indigo-500 focus:outline-none"
          />
        )}

        {samples?.resume && (
          <button
            type="button"
            onClick={() => update({ resumeMode: "paste", resumeFile: null, resumeText: samples.resume })}
            className="mt-2 text-sm text-indigo-600 hover:underline"
          >
            Use the sample resume (fake person)
          </button>
        )}
      </div>

      {/* job posting + one-click sample postings for every kind of SWE role */}
      <div>
        <label className="font-semibold text-slate-900" htmlFor="job">
          Job posting
        </label>
        {samples && samples.jobs.length > 0 && (
          <div className="mt-2 flex flex-wrap items-center gap-1.5 text-sm">
            <span className="text-slate-500">Try a sample:</span>
            {samples.jobs.map((j) => (
              <button
                key={j.role}
                type="button"
                onClick={() => update({ jobText: j.text })}
                className="rounded-full border border-slate-300 px-2.5 py-0.5 text-slate-700 hover:border-indigo-400 hover:text-indigo-700"
              >
                {j.label}
              </button>
            ))}
          </div>
        )}
        <textarea
          id="job"
          value={form.jobText}
          onChange={(e) => update({ jobText: e.target.value })}
          rows={10}
          placeholder="Paste the job posting"
          className="mt-2 w-full rounded-lg border border-slate-300 p-3 text-sm focus:border-indigo-500 focus:outline-none"
        />
      </div>

      {/* options */}
      <div className="flex flex-wrap items-end gap-4">
        <label className="text-sm">
          <span className="block font-medium text-slate-700">Role</span>
          <select
            value={form.role}
            onChange={(e) => update({ role: e.target.value })}
            className="mt-1 rounded-lg border border-slate-300 px-2 py-1.5"
          >
            <option value="auto">Auto-detect from posting</option>
            {roles.map((r) => (
              <option key={r.id} value={r.id} title={r.description}>
                {r.label}
              </option>
            ))}
          </select>
        </label>
        <label className="flex items-center gap-2 pb-1.5 text-sm text-slate-700" title="loads an embedding model on the first run, takes a few seconds">
          <input type="checkbox" checked={form.semantic} onChange={(e) => update({ semantic: e.target.checked })} />
          Semantic matching (slower)
        </label>
      </div>

      {error && <p className="rounded-lg bg-rose-50 px-3 py-2 text-sm text-rose-700">{error}</p>}

      <button
        type="submit"
        disabled={loading}
        className="w-full rounded-lg bg-indigo-600 px-4 py-2.5 font-semibold text-white hover:bg-indigo-700 disabled:cursor-wait disabled:opacity-60"
      >
        {loading ? "Analyzing..." : "Analyze"}
      </button>
    </form>
  );
}
