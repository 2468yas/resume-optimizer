// TypeScript copies of the pydantic models in backend/app/schemas.py.
// Same names + same fields on purpose: tests/test_frontend.py checks they haven't drifted apart.

export interface Scores {
  overall: number;
  keyword_overall: number;
  semantic_match?: number | null; // only when semantic scoring ran
  skills_coverage: number | null; // null = the posting names no known skills
  keyword_coverage: number | null;
}

export interface SkillRow {
  skill: string;
  category: string;
  job_mentions: number;
  resume_mentions?: number | null;
  synonym?: boolean | null; // true = same skill, different wording
  tip?: string | null;
}

export interface SkillsReport {
  matched: SkillRow[];
  missing: SkillRow[];
  extra_on_resume: string[];
  engine: string; // "spacy" (EntityRuler) or "regex" (fallback when spaCy isn't installed)
}

export interface KeywordRow {
  keyword: string;
  importance: number;
  resume_mentions: number;
}

export interface KeywordsReport {
  matched: KeywordRow[];
  missing: KeywordRow[];
}

export interface SectionsReport {
  found: string[];
  missing_expected: string[];
}

export interface SemanticMatch {
  requirement: string;
  best_bullet: string;
  score: number;
}

export interface SemanticReport {
  score: number | null;
  covered: number;
  total: number;
  matches: SemanticMatch[];
  weak_spots: SemanticMatch[];
  error?: string | null;
}

export interface RoleCandidate {
  id: string;
  label: string;
  score: number;
}

export interface RoleReport {
  id: string;
  label: string;
  auto_detected: boolean;
  confidence: number | null;
  candidates: RoleCandidate[];
  core_skills_on_resume: string[];
  common_skills_missing: string[];
}

export interface BulletIssue {
  code: string;
  message: string;
}

export interface BulletCheck {
  text: string;
  section: string;
  entry: string;
  score: number;
  verb_strength: "strong" | "ok" | "weak" | "none";
  tense: string | null;
  has_metric: boolean;
  words: number;
  issues: BulletIssue[];
}

export interface OverusedVerb {
  verb: string;
  count: number;
}

export interface BulletsReport {
  score: number | null;
  total: number;
  strong_starts: number;
  with_metrics: number;
  tense: string | null;
  metric_ideas: string;
  overused_verbs: OverusedVerb[];
  bullets: BulletCheck[];
  tips: string[];
}

export interface ContactInfo {
  email: string | null;
  phone: string | null;
  linkedin: string | null;
  github: string | null;
  website: string | null;
  location: string | null;
}

export interface UnusualHeader {
  header: string;
  suggestion: string;
}

export interface FileLayout {
  file_type: string;
  pages: number | null;
  multi_column: boolean;
  column_pages: number[];
  tables: number;
  images: number;
  text_boxes: number;
  scanned: boolean;
  header_footer_contact: boolean;
}

export type CheckStatus = "pass" | "warn" | "fail" | "skip";

export interface AtsCheck {
  id: string;
  label: string;
  status: CheckStatus;
  message: string;
}

export interface AtsReport {
  score: number | null;
  file_type: string;
  pages: number;
  pages_estimated: boolean;
  contact: ContactInfo;
  unusual_headers: UnusualHeader[];
  layout: FileLayout | null;
  checks: AtsCheck[];
  tips: string[];
}

export interface CategoryCoverage {
  category: string; // skills_db category: language, backend, ml, systems...
  label: string; // "ML / AI"
  coverage: number; // 0-100, weighted by how often the posting mentions each skill
  job_mentions: number;
  matched_mentions: number;
  matched: string[];
  missing: string[];
}

export interface KeywordBar {
  keyword: string;
  importance: number;
  resume_mentions: number;
  on_resume: boolean;
}

export interface SectionBreakdown {
  section: string;
  label: string;
  words: number;
  bullets: number;
  bullet_score: number | null; // null = no bullets in that section
  skills: string[];
  keywords: string[];
}

// a ready-to-draw plotly figure, built by backend/app/charts.py
export interface PlotlyFigure {
  data: Record<string, unknown>[];
  layout: Record<string, unknown>;
}

export interface ChartFigure {
  id: string; // skill_categories / keywords / sections
  title: string;
  description: string;
  figure: PlotlyFigure;
}

export interface ChartsReport {
  skill_categories: CategoryCoverage[];
  keywords: KeywordBar[];
  sections: SectionBreakdown[];
  figures: ChartFigure[]; // only the charts that have something to show
}

// found by backend/app/ner.py: looks like a skill/tool, but isn't in the skill list (so not scored)
export type Evidence = "list" | "cue" | "shape" | "noun_phrase";

export interface DiscoveredSkill {
  term: string;
  mentions: number;
  evidence: Evidence[]; // why we think it's a skill
  context: string; // the line it was found in
}

export interface DiscoveredJobSkill {
  term: string;
  mentions: number;
  evidence: Evidence[];
  context: string;
  resume_mentions: number;
  on_resume: boolean;
}

export interface DiscoveryReport {
  engine: string | null; // which spaCy pipeline ran, null if it couldn't load
  job: DiscoveredJobSkill[]; // in the posting, best guess first
  resume: DiscoveredSkill[]; // only on the resume
  missing: string[]; // in the posting but not on the resume
  error: string | null;
}

export interface AnalyzeResponse {
  scores: Scores;
  skills: SkillsReport;
  keywords: KeywordsReport;
  sections: SectionsReport;
  semantic?: SemanticReport | null;
  role: RoleReport;
  bullets: BulletsReport;
  ats: AtsReport;
  charts: ChartsReport;
  discovered: DiscoveryReport;
  suggestions: string[];
}

export interface RolePresetInfo {
  id: string;
  label: string;
  description: string;
  skills: string[];
  sample_job: string | null;
}

export interface SampleJob {
  role: string;
  label: string;
  text: string;
}

export interface SamplesResponse {
  resume: string;
  jobs: SampleJob[];
}

export interface HealthResponse {
  status: string;
  version: string;
}

// your own skill list (backend/app/skills_db.py, saved in custom_skills.json)
export interface SkillCategory {
  id: string; // language, backend, ml, systems...
  label: string; // Languages, Backend, ML / AI, Systems / HPC...
}

export interface CustomSkill {
  skill: string;
  category: string;
  aliases: string[];
}

export interface CustomSkillsResponse {
  categories: SkillCategory[];
  skills: CustomSkill[];
  editable: boolean; // false = the server turned edits off
}
