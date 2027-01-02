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

export interface ClassifierModelInfo {
  source: string; // "saved model" or "trained on the fly"
  examples: number; // how many labeled bullets it learned from
}

// the PyTorch classifier's opinion of one bullet (backend/app/classifier.py)
export interface BulletVerdict {
  label: "strong" | "weak";
  strong_prob: number; // 0-1
  confidence: "sure" | "leaning" | "unsure";
  agrees_with_rules: boolean; // false = the net and the rule checks disagree
}

// a suggested better version of a bullet (backend/app/rewrite.py). [bracketed] bits are for you to fill in
export interface BulletRewrite {
  text: string | null; // null = the templates had nothing to change, see changes / alt_verbs
  changes: string[];
  placeholders: string[]; // "[X]", "[N]", "[how / with what]"...
  alt_verbs: string[];
  score_after: number | null; // rules-only score once the placeholders are filled in
  source: "template" | "llm";
  tense: "past" | "present"; // what tense the rewrite is in, sent back for "ask the LLM"
}

// GET /llm: is there an LLM on the server? no -> the "ask the LLM" button stays hidden
export interface LlmInfo {
  enabled: boolean;
  model: string | null;
}

// POST /bullets/rewrite/llm: one bullet, template vs LLM side by side
export interface RewriteCompare {
  text: string; // the original bullet
  role: string;
  score: number; // rules-only score of the original
  issues: string[];
  template: BulletRewrite;
  llm: BulletRewrite | null; // null = the LLM failed or its answer didn't pass the guard
  error: string | null; // why llm is null
}

export interface BulletCheck {
  text: string;
  section: string;
  entry: string;
  score: number; // 60% rules + 40% classifier when it ran, otherwise = rule_score
  rule_score: number; // rule checks only
  verb_strength: "strong" | "ok" | "weak" | "none";
  tense: string | null;
  has_metric: boolean;
  words: number;
  issues: BulletIssue[];
  classifier?: BulletVerdict | null; // null = classifier didn't run
  rewrite?: BulletRewrite | null; // null = nothing wrong with this bullet
}

export interface OverusedVerb {
  verb: string;
  count: number;
}

export interface BulletClassifierSummary {
  strong: number;
  weak: number;
  disagreements: number;
  weight: number; // share of each bullet's score that comes from the classifier (0.4)
  model: ClassifierModelInfo | null;
  error?: string | null; // set when it couldn't run (e.g. no torch on the server)
}

export interface BulletsReport {
  score: number | null;
  rule_score: number | null; // same average, rules only
  total: number;
  strong_starts: number;
  with_metrics: number;
  tense: string | null;
  metric_ideas: string;
  overused_verbs: OverusedVerb[];
  bullets: BulletCheck[];
  tips: string[];
  classifier?: BulletClassifierSummary | null; // null = classifier wasn't asked for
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
