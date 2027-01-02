// The whole app is one page: form on the left, report on the right.
import { useEffect, useState } from "react";

import { analyze, API_URL, getCustomSkills, getHealth, getLlm, getRoles, getSamples } from "./api";
import InputForm, { EMPTY_FORM, type FormState } from "./components/InputForm";
import Report from "./components/Report";
import { validateInput } from "./format";
import type { AnalyzeResponse, CustomSkillsResponse, LlmInfo, RolePresetInfo, SamplesResponse } from "./types";

export default function App() {
  const [form, setForm] = useState<FormState>(EMPTY_FORM);
  const [roles, setRoles] = useState<RolePresetInfo[]>([]);
  const [samples, setSamples] = useState<SamplesResponse | null>(null);
  const [custom, setCustom] = useState<CustomSkillsResponse | null>(null); // your own skill list
  const [llm, setLlm] = useState<LlmInfo | null>(null); // the server's LLM, if it has one
  const [apiStatus, setApiStatus] = useState<"checking" | "up" | "down">("checking");
  const [report, setReport] = useState<AnalyzeResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // on load: is the backend up, and grab the role list + sample data for the form
  useEffect(() => {
    getHealth()
      .then(() => setApiStatus("up"))
      .catch(() => setApiStatus("down"));
    getRoles().then(setRoles).catch(() => {});
    getSamples().then(setSamples).catch(() => {});
    getCustomSkills().then(setCustom).catch(() => {});
    getLlm().then(setLlm).catch(() => {}); // older backend / no LLM -> no "ask the LLM" buttons
  }, []);

  // you added / removed a skill: reload the list and re-run the report so it counts right away
  function onSkillsChanged() {
    getCustomSkills().then(setCustom).catch(() => {});
    if (report) onSubmit();
  }

  async function onSubmit() {
    // the upload tab only sends the file, the paste tab only sends the text
    const resumeFile = form.resumeMode === "upload" ? form.resumeFile : null;
    const resumeText = form.resumeMode === "paste" ? form.resumeText : "";
    const problem = validateInput({ jobText: form.jobText, resumeText, resumeFile });
    if (problem) {
      setError(problem);
      return;
    }
    setError(null);
    setLoading(true);
    try {
      setReport(await analyze({ jobText: form.jobText, resumeFile, resumeText, role: form.role, semantic: form.semantic }));
      setApiStatus("up");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="min-h-screen text-slate-900">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-6 py-4">
          <div>
            <h1 className="text-xl font-bold">Resume Optimizer</h1>
            <p className="text-sm text-slate-500">See what your resume is missing for a specific job posting.</p>
          </div>
          <span className="flex items-center gap-2 text-xs text-slate-500" title={API_URL}>
            <span
              className={`h-2 w-2 rounded-full ${
                apiStatus === "up" ? "bg-emerald-500" : apiStatus === "down" ? "bg-rose-500" : "bg-slate-300"
              }`}
            />
            API {apiStatus === "checking" ? "..." : apiStatus}
          </span>
        </div>
      </header>

      <main className="mx-auto grid max-w-7xl gap-6 px-6 py-6 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
        <div className="lg:sticky lg:top-6 lg:self-start">
          {apiStatus === "down" && (
            <p className="mb-4 rounded-lg bg-amber-50 px-3 py-2 text-sm text-amber-800">
              Can't reach the API at {API_URL}. Start it with <code>uvicorn backend.app.main:app --reload</code>
            </p>
          )}
          <InputForm
            form={form}
            setForm={setForm}
            roles={roles}
            samples={samples}
            loading={loading}
            error={error}
            onSubmit={onSubmit}
          />
        </div>
        <div>
          {report ? (
            <Report report={report} custom={custom} onSkillsChanged={onSkillsChanged} llm={llm} />
          ) : (
            <div className="flex h-full min-h-64 items-center justify-center rounded-xl border-2 border-dashed border-slate-200 p-8 text-center text-slate-400">
              Your report shows up here. No resume handy? Use the sample resume and pick a sample posting.
            </div>
          )}
        </div>
      </main>
    </div>
  );
}
