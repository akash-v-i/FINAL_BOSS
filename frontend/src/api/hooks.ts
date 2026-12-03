import { useRef } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  ApiError,
  deleteAnalysis,
  fetchAnalysesList,
  fetchAnalysis,
  fetchWhatIf,
  fetchEvaluation,
  fetchHealth,
  fetchPolicy,
  runGatewayDemo,
  sanitizeAnalysis,
  uploadAnalysis,
  scanText,
  scanUrl,
  fetchVlmStatus,
  fetchTextEvaluation,
  fetchAnalytics,
  verifyLedger,
  sendFeedback,
  fetchIncidents,
  fetchMe,
} from './client'
import { IN_FLIGHT_STATUSES, type FeedbackEntry, type FeedbackVerdict, type JobView } from '../types'

export function useUploadAnalysis() {
  const queryClient = useQueryClient()
  return useMutation<JobView, ApiError, File>({
    mutationFn: uploadAnalysis,
    onSuccess: (job) => {
      queryClient.setQueryData(['analysis', job.id], job)
      queryClient.invalidateQueries({ queryKey: ['analyses-list'] })
    },
  })
}

// Most scans finish in well under a second (detectors run in parallel), so
// poll fast at first for a snappy feel -- but back off for the rare slow one
// (a big image, a cold CNN model load) instead of hammering the API every
// 400ms for a 20-second scan. Caps at 2s; still feels live, far less chatter.
function pollIntervalMs(elapsedMs: number): number {
  if (elapsedMs < 2000) return 400
  if (elapsedMs < 6000) return 900
  return 2000
}

export function useAnalysis(jobId: string | null) {
  // Keyed on jobId so navigating directly between two different in-flight
  // jobs (without this hook unmounting) can't inherit a stale start time.
  const pollState = useRef<{ jobId: string | null; startedAt: number | null }>({
    jobId: null,
    startedAt: null,
  })

  return useQuery({
    queryKey: ['analysis', jobId],
    queryFn: () => fetchAnalysis(jobId as string),
    enabled: jobId !== null,
    // Poll while the job is still queued/processing (detectors run in a
    // background task); TanStack Query dedupes/cancels this automatically
    // once the component unmounts or the job settles.
    refetchInterval: (query) => {
      if (pollState.current.jobId !== jobId) {
        pollState.current = { jobId, startedAt: null }
      }
      const data = query.state.data as JobView | undefined
      if (!data || IN_FLIGHT_STATUSES.includes(data.status)) {
        if (pollState.current.startedAt === null) pollState.current.startedAt = Date.now()
        return pollIntervalMs(Date.now() - pollState.current.startedAt)
      }
      pollState.current.startedAt = null
      return false
    },
  })
}

export function useAnalysesList() {
  return useQuery({
    queryKey: ['analyses-list'],
    queryFn: () => fetchAnalysesList(),
  })
}

export function useSanitizeAnalysis() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: sanitizeAnalysis,
    onSuccess: (data) => {
      queryClient.setQueryData(['analysis', data.job.id], data.job)
      queryClient.invalidateQueries({ queryKey: ['analyses-list'] })
    },
  })
}

export function usePolicy() {
  return useQuery({
    queryKey: ['gateway-policy'],
    queryFn: () => fetchPolicy(),
    staleTime: 60_000,
  })
}

export function useEvaluation() {
  return useQuery({
    queryKey: ['gateway-evaluation'],
    queryFn: () => fetchEvaluation(),
    staleTime: 300_000,
  })
}

export function useGatewayDemo() {
  const queryClient = useQueryClient()
  return useMutation<import('../types').GatewayDemoResponse, ApiError, { file: File; prompt: string }>({
    mutationFn: ({ file, prompt }) => runGatewayDemo(file, prompt),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ['analyses-list'] }),
  })
}

export function useDeleteAnalysis() {
  const queryClient = useQueryClient()
  return useMutation<void, ApiError, string>({
    mutationFn: deleteAnalysis,
    onSuccess: (_data, jobId) => {
      queryClient.removeQueries({ queryKey: ['analysis', jobId] })
      queryClient.invalidateQueries({ queryKey: ['analyses-list'] })
    },
  })
}

/** Whether the API answers at all; drives an honest "not connected" state. */
export function useBackendHealth() {
  return useQuery({
    queryKey: ['backend-health'],
    queryFn: fetchHealth,
    retry: false,
    refetchInterval: 15_000,
  })
}

export function useScanUrl() {
  const queryClient = useQueryClient()
  return useMutation<JobView, ApiError, string>({
    mutationFn: scanUrl,
    onSuccess: (job) => {
      queryClient.setQueryData(['analysis', job.id], job)
      queryClient.invalidateQueries({ queryKey: ['analyses-list'] })
    },
  })
}

export function useScanText() {
  return useMutation<import('../types').TextScanResponse, ApiError, string>({ mutationFn: scanText })
}

export function useVlmStatus() {
  return useQuery({ queryKey: ['vlm-status'], queryFn: fetchVlmStatus, staleTime: 60_000, retry: false })
}

export function useTextEvaluation() {
  return useQuery({ queryKey: ['gateway-evaluation-text'], queryFn: fetchTextEvaluation, staleTime: 300_000, retry: false })
}

export function useAnalytics() {
  return useQuery({ queryKey: ['analytics'], queryFn: fetchAnalytics, staleTime: 15_000 })
}

export function useLedgerVerification() {
  return useMutation({ mutationFn: verifyLedger })
}

export function useFeedback(jobId: string) {
  const queryClient = useQueryClient()
  return useMutation<FeedbackEntry, ApiError, FeedbackVerdict>({
    mutationFn: (verdict) => sendFeedback(jobId, verdict),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ['analytics'] }),
  })
}

export function useWhatIf(jobId: string | null, enabled: boolean) {
  return useQuery({
    queryKey: ['what-if', jobId],
    queryFn: () => fetchWhatIf(jobId as string),
    enabled: jobId !== null && enabled,
    staleTime: Infinity,
  })
}

/** Who the API thinks is calling, and whether they may open the console. */
export function useMe(enabled = true) {
  return useQuery({ queryKey: ['me'], queryFn: fetchMe, enabled, retry: 1, staleTime: 60_000 })
}

export function useIncidents() {
  return useQuery({ queryKey: ['chat-incidents'], queryFn: fetchIncidents, refetchInterval: 10_000 })
}
