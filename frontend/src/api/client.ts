import type { ExtractResult, ChatIncident, ChatResponse, Me, Analytics, FeedbackEntry, FeedbackVerdict, GatewayDemoResponse, LedgerVerification, JobList, JobView, RiskAssessment, SanitizeResponse, TextScanResponse, VlmStatus } from '../types'

type TokenGetter = () => Promise<string | null>
let getToken: TokenGetter | null = null

/** Called by the auth bridge so every API request can carry the session token. */
export function setTokenGetter(getter: TokenGetter | null) {
  getToken = getter
}

/** fetch with the signed-in user's token attached, when sign-in is enabled. */
async function apiFetch(input: string, init: RequestInit = {}): Promise<Response> {
  const token = getToken ? await getToken() : null
  const headers = new Headers(init.headers)
  if (token) headers.set('Authorization', `Bearer ${token}`)
  return fetch(input, { ...init, headers })
}

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

async function unwrap<T>(response: Response): Promise<T> {
  if (!response.ok) {
    let detail = response.statusText
    try {
      const body = await response.json()
      detail = body.detail ?? detail
    } catch {
      // response had no JSON body -- fall back to statusText
    }
    throw new ApiError(response.status, detail)
  }
  return response.json() as Promise<T>
}

export async function uploadAnalysis(file: File): Promise<JobView> {
  const formData = new FormData()
  formData.append('file', file)
  const response = await apiFetch('/api/v1/analyses', { method: 'POST', body: formData })
  return unwrap<JobView>(response)
}

export async function fetchAnalysis(jobId: string): Promise<JobView> {
  const response = await apiFetch(`/api/v1/analyses/${jobId}`)
  return unwrap<JobView>(response)
}

export async function fetchWhatIf(jobId: string): Promise<Record<'strict' | 'balanced' | 'lenient', RiskAssessment>> {
  const response = await apiFetch(`/api/v1/analyses/${jobId}/what-if`)
  return unwrap<Record<'strict' | 'balanced' | 'lenient', RiskAssessment>>(response)
}

export async function fetchAnalysesList(limit = 50): Promise<JobList> {
  const response = await apiFetch(`/api/v1/analyses?limit=${limit}`)
  return unwrap<JobList>(response)
}

export function reportUrl(jobId: string): string {
  return `/api/v1/analyses/${jobId}/report.json`
}

export function imageUrl(jobId: string): string {
  return `/api/v1/analyses/${jobId}/image`
}

export function thumbnailUrl(jobId: string): string {
  return `/api/v1/analyses/${jobId}/thumbnail`
}

export function ledgerCsvUrl(): string {
  return '/api/v1/ledger.csv'
}

export async function sanitizeAnalysis(jobId: string) {
  const response = await apiFetch(`/api/v1/analyses/${jobId}/sanitize`, { method: 'POST' })
  return unwrap<SanitizeResponse>(response)
}

export async function fetchPolicy() {
  const response = await apiFetch('/api/v1/policy')
  return unwrap<import('../types').PolicyView>(response)
}

export async function fetchEvaluation() {
  const response = await apiFetch('/api/v1/evaluation')
  return unwrap<import('../types').EvaluationReport>(response)
}

export async function runGatewayDemo(file: File, prompt: string) {
  const formData = new FormData()
  formData.append('file', file)
  formData.append('prompt', prompt)
  const response = await apiFetch('/api/v1/gateway/demo', { method: 'POST', body: formData })
  return unwrap<GatewayDemoResponse>(response)
}

export async function deleteAnalysis(jobId: string): Promise<void> {
  const response = await apiFetch(`/api/v1/analyses/${jobId}`, { method: 'DELETE' })
  if (!response.ok) await unwrap<never>(response)
}

export async function fetchHealth(): Promise<{ status: string; version: string }> {
  const response = await fetch('/health')
  return unwrap(response)
}

export function originalUrl(jobId: string): string {
  return `/api/v1/analyses/${jobId}/original`
}

export type RevealView = 'contrast' | 'channel_difference' | 'low_bit_plane'

export function revealUrl(jobId: string, view: RevealView): string {
  return `/api/v1/analyses/${jobId}/reveal/${view}.png`
}

export async function scanUrl(url: string): Promise<JobView> {
  const response = await apiFetch('/api/v1/analyses/url', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ url }),
  })
  return unwrap<JobView>(response)
}

export async function scanText(text: string): Promise<TextScanResponse> {
  const response = await apiFetch('/api/v1/text/scan', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text }),
  })
  return unwrap<TextScanResponse>(response)
}

export async function fetchVlmStatus(): Promise<VlmStatus> {
  const response = await apiFetch('/api/v1/vlm/status')
  return unwrap<VlmStatus>(response)
}

export async function fetchTextEvaluation() {
  const response = await apiFetch('/api/v1/evaluation/text')
  return unwrap<import('../types').TextEvaluationReport>(response)
}

export async function fetchAnalytics(): Promise<Analytics> {
  return unwrap<Analytics>(await apiFetch('/api/v1/analytics'))
}

export async function verifyLedger(): Promise<LedgerVerification> {
  return unwrap<LedgerVerification>(await apiFetch('/api/v1/ledger/verify'))
}

export async function sendFeedback(jobId: string, verdict: FeedbackVerdict, note = ''): Promise<FeedbackEntry> {
  const response = await apiFetch(`/api/v1/analyses/${jobId}/feedback`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ verdict, note }),
  })
  return unwrap<FeedbackEntry>(response)
}

export async function fetchMe(): Promise<Me> {
  return unwrap<Me>(await apiFetch('/api/v1/me'))
}

export async function sendChat(prompt: string, files: File[], signal?: AbortSignal): Promise<ChatResponse> {
  const form = new FormData()
  form.append('prompt', prompt)
  for (const file of files) form.append('files', file)
  return unwrap<ChatResponse>(await apiFetch('/api/v1/chat', { method: 'POST', body: form, signal }))
}

export async function fetchIncidents(): Promise<ChatIncident[]> {
  const body = await unwrap<{ incidents: ChatIncident[] }>(await apiFetch('/api/v1/admin/incidents'))
  return body.incidents
}

export async function extractFromFile(file: File): Promise<ExtractResult> {
  const formData = new FormData()
  formData.append('file', file)
  return unwrap<ExtractResult>(await apiFetch('/api/v1/extract', { method: 'POST', body: formData }))
}

export async function extractFromScan(jobId: string): Promise<ExtractResult> {
  return unwrap<ExtractResult>(await apiFetch(`/api/v1/analyses/${jobId}/extract`))
}
