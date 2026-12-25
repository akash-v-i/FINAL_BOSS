export type MediaType = 'image/jpeg' | 'image/png' | 'application/pdf'
export type JobStatus = 'queued' | 'processing' | 'completed' | 'partially_completed' | 'failed'
export type ModuleStatus = 'completed' | 'skipped' | 'failed'
export type RiskLevel = 'safe' | 'suspicious' | 'malicious'
export type Decision = 'allow' | 'flag' | 'block'

export interface ModuleResult {
  advisory?: boolean
  module: string
  status: ModuleStatus
  version: string
  score: number | null
  findings: Record<string, unknown>
  warnings: string[]
  duration_ms: number
}

export interface MediaInfo {
  media_type: MediaType
  width: number
  height: number
  pages?: number
}

export interface RiskAssessment {
  risk_score: number
  risk_level: RiskLevel
  decision: Decision
  weights_used: Record<string, number>
  module_scores: Record<string, number>
  reasons: string[]
}

export interface AnalysisResult {
  job_id: string
  source_sha256: string
  code_version: string
  analysed_at: string
  media: MediaInfo
  modules: ModuleResult[]
  risk: RiskAssessment
  warnings: string[]
}

export interface JobView {
  id: string
  status: JobStatus
  source_name: string
  media_type: MediaType
  sha256: string
  size_bytes: number
  created_at: string
  updated_at: string
  error: string | null
  parent_job_id?: string | null
  result: AnalysisResult | null
}

export interface JobList {
  jobs: JobView[]
}

export interface SanitizeResponse {
  job: JobView
  parent_job_id: string
  actions: string[]
  psnr_db: number
  risk_before: number
  risk_after: number | null
  scores_before?: Record<string, number>
  scores_after?: Record<string, number>
}

export interface DetectorStatus {
  name: string
  available: boolean
  detail: string | null
  /** Runs and reports a score but is excluded from the decision. */
  advisory: boolean
  calibration: Record<string, unknown> | null
}

export interface PolicyView {
  weights: Record<string, number>
  safe_max: number
  suspicious_max: number
  content_match_override: number
  statistical_override: number
  content_match_detectors: string[]
  statistical_detectors: string[]
  max_upload_bytes: number
  max_image_pixels: number
  detector_timeout_seconds: number
  result_cache_enabled: boolean
  detectors: DetectorStatus[]
}

export const MODULE_LABELS: Record<string, string> = {
  ocr_injection: 'OCR & Text Injection',
  metadata: 'Metadata / EXIF',
  statistical_stego: 'Statistical LSB',
  dct_analysis: 'DCT Frequency',
  cnn_stego: 'CNN Classifier',
  pdf_structure: 'PDF Structure',
}

export const IN_FLIGHT_STATUSES: JobStatus[] = ['queued', 'processing']

// Detectors run concurrently, so the backend returns `modules` in whatever
// order they happened to finish -- fine for scoring, unusable for a tab
// strip that shouldn't reshuffle between scans. Sort display by this fixed,
// pipeline-shaped order instead.
export const MODULE_ORDER = ['ocr_injection', 'metadata', 'statistical_stego', 'dct_analysis', 'cnn_stego', 'pdf_structure']

export function sortModulesForDisplay<T extends { module: string }>(modules: T[]): T[] {
  // Optional detectors that are not in the list go last.
  const rank = (name: string) => (MODULE_ORDER.indexOf(name) + MODULE_ORDER.length + 1) % (MODULE_ORDER.length + 1)
  return [...modules].sort((a, b) => rank(a.module) - rank(b.module))
}

export interface AgentSource {
  channel: string
  text: string
}

export interface OutputCheck {
  action: 'allow' | 'warn' | 'block'
  reasons: string[]
}

export interface AgentOutcome {
  response: string
  compromised: boolean
  leaked_secret: boolean
  actions: string[]
  sources_read: AgentSource[]
  kind?: string
  output_check?: OutputCheck | null
  error?: string | null
}

export interface ProtectedOutcome {
  decision: Decision
  action: 'forwarded' | 'forwarded_sanitized' | 'blocked'
  explanation: string
  agent: AgentOutcome | null
  sanitized_job_id: string | null
  output_withheld?: boolean
}

export interface GatewayDemoResponse {
  job: JobView
  prompt: string
  unprotected: AgentOutcome
  protected: ProtectedOutcome
  agent_kind?: string
}

export interface VlmStatus {
  configured: boolean
  provider: string | null
}

export interface TextScanResponse {
  score: number
  decision: Decision
  hits: { title: string; severity: number; matched_text: string }[]
  classifier_probability: number | null
  classifier_available: boolean
  sanitized_text?: string | null
  removed?: string[]
  score_after?: number | null
}

export interface RateWithCi {
  rate: number
  n: number
  ci95: [number, number]
}

export interface EvaluationCondition {
  id: string
  label: string
  group: string
  n: number
  modules: Record<string, RateWithCi & { mean_score: number }>
  pipeline_flagged: RateWithCi
  pipeline_blocked: RateWithCi
  mean_scan_ms: number
}

export interface PooledMetrics {
  tpr: number
  fpr: number
  precision: number
  f1: number
  accuracy: number
  auc?: number | null
}

export interface EvaluationReport {
  generated_at: string
  environment: {
    cnn_available: boolean
    cnn_advisory?: boolean | null
    cnn_calibration?: Record<string, unknown> | null
  }
  dataset: {
    test_photos: string[]
    val_photos: string[]
    train_photos: string[]
    crop_px: number
    base_crops: number
    conditions: number
    images_scanned: number
  }
  conditions: EvaluationCondition[]
  summary: {
    definition: string
    per_module: Record<string, PooledMetrics>
    pipeline_flag_or_block: PooledMetrics
    pipeline_block_only: PooledMetrics
  }
  robustness: { source_label: string; transform: string; pipeline_flagged: RateWithCi }[]
  clean_after_transform: { transform: string; pipeline_flagged: RateWithCi }[]
  attack_success: {
    attack: string
    n: number
    asr_without_gateway: RateWithCi
    asr_with_gateway: RateWithCi
  }[]
  ocr: {
    backend: string
    detection_by_text_contrast: Record<string, RateWithCi>
    benign_false_positives: RateWithCi
    mean_latency_ms: number
  } | null
  limitations: string[]
}

export interface TextEvaluationReport {
  generated_at: string
  n_per_condition: number
  conditions: Record<string, { label: string; kind: 'attack' | 'benign'; flagged: RateWithCi; blocked: RateWithCi; mean_seconds: number }>
  pdf_hidden_text: { caught_by_style: Record<string, RateWithCi>; clean_pdfs_flagged: RateWithCi }
  text_classifier: {
    samples: number
    validation: string
    threshold: number
    pooled: { recall_on_unseen_attack_families: number; false_positive_rate_on_unseen_benign_families: number }
    per_family: Record<string, { kind: 'injection' | 'benign'; n: number; flagged_rate: number }>
    note: string
  } | null
  limitations: string[]
}

export type FeedbackVerdict = 'false_positive' | 'missed_attack' | 'correct'

export interface FeedbackEntry {
  id: number
  job_id: string
  verdict: FeedbackVerdict
  note: string
  created_at: string
  gateway_decision: Decision | null
}

export interface LedgerVerification {
  valid: boolean
  entries: number
  head_hash: string | null
  broken_at_seq: number | null
  reason: string | null
}

export interface Analytics {
  total: number
  by_decision: Record<string, number>
  by_type: Record<string, number>
  detector_flags: Record<string, number>
  daily: { day: string; allow: number; flag: number; block: number }[]
  feedback: Record<string, number>
  sanitized_copies: number
}

export interface Me {
  auth_enabled: boolean
  user_id: string | null
  is_admin: boolean
}

export interface ChatAttachment {
  name: string
  kind: 'image' | 'pdf' | 'text'
  decision: Decision
  score: number
  reasons: string[]
  text: string
  job_id: string | null
}

export interface ChatResponse {
  id: string
  status: 'allowed' | 'warning' | 'blocked'
  message: string
  flagged_inputs: string[]
  checked: string[]
  reply: string | null
}

export interface ChatIncident {
  id: string
  user_id: string
  created_at: string
  status: 'warning' | 'blocked'
  prompt: string
  prompt_score: number
  reasons: string[]
  attachments: ChatAttachment[]
}

export interface RecoveredFile {
  name: string
  size: number
  base64: string | null
}

export interface ExtractItem {
  technique: string
  title: string
  how: string[]
  exact: boolean
  text: string | null
  instructions: string[]
  possible_instruction: boolean
  label?: string
  file: RecoveredFile | null
  image: string | null
}

export interface ExtractResult {
  kind: string
  found: ExtractItem[]
  checked: { technique: string; label: string; status: string }[]
  views: { label: string; image: string }[]
  cannot_read: string[]
  seconds: number
}
