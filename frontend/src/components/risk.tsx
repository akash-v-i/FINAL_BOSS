import { CircleCheck, CircleSlash, OctagonX, TriangleAlert, CircleHelp } from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import { cn } from '@/lib/utils'
import { formatScore } from '@/lib/format'
import type { Decision, JobView, ModuleStatus } from '@/types'

const DECISION = {
  allow: { label: 'Allowed', icon: CircleCheck, className: 'border-safe/30 bg-safe-muted text-safe' },
  flag: { label: 'Flagged', icon: TriangleAlert, className: 'border-flag/30 bg-flag-muted text-flag' },
  block: { label: 'Blocked', icon: OctagonX, className: 'border-block/30 bg-block-muted text-block' },
} as const

export function DecisionBadge({ decision, className }: { decision: Decision; className?: string }) {
  const { label, icon: Icon, className: tone } = DECISION[decision]
  return (
    <Badge variant="outline" className={cn('gap-1', tone, className)}>
      <Icon aria-hidden />
      {label}
    </Badge>
  )
}

/** Decision for a job, or its pipeline state when there is no result yet. */
export function JobStatusBadge({ job }: { job: JobView }) {
  if (job.result) return <DecisionBadge decision={job.result.risk.decision} />
  if (job.status === 'failed') {
    return (
      <Badge variant="outline" className="gap-1 border-block/30 bg-block-muted text-block">
        <CircleSlash aria-hidden />
        Failed
      </Badge>
    )
  }
  return (
    <Badge variant="outline" className="gap-1 text-muted-foreground">
      <CircleHelp aria-hidden />
      {job.status === 'queued' ? 'Queued' : 'Scanning'}
    </Badge>
  )
}

export type DetectorState = 'active' | 'advisory' | 'unavailable' | 'failed'

const STATE_COPY: Record<DetectorState, { label: string; className: string }> = {
  active: { label: 'Active', className: 'text-muted-foreground' },
  advisory: { label: 'Advisory', className: 'border-flag/30 bg-flag-muted text-flag' },
  unavailable: { label: 'Unavailable', className: 'text-muted-foreground' },
  failed: { label: 'Failed', className: 'border-block/30 bg-block-muted text-block' },
}

export function DetectorStateBadge({ state }: { state: DetectorState }) {
  const { label, className } = STATE_COPY[state]
  return (
    <Badge variant="outline" className={className}>
      {label}
    </Badge>
  )
}

export function moduleState(status: ModuleStatus, advisory?: boolean): DetectorState {
  if (status === 'failed') return 'failed'
  if (status === 'skipped') return 'unavailable'
  return advisory ? 'advisory' : 'active'
}

type Tone = 'neutral' | 'flag' | 'block'

export function toneForScore(score: number): Tone {
  if (score >= 0.6) return 'block'
  if (score >= 0.3) return 'flag'
  return 'neutral'
}

const FILL: Record<Tone, string> = {
  neutral: 'bg-foreground/45',
  flag: 'bg-flag',
  block: 'bg-block',
}

/** A thin score meter. `score` is 0..1; the fill animates with transform only. */
export function ScoreMeter({
  score,
  tone,
  muted = false,
  className,
}: {
  score: number
  tone?: Tone
  muted?: boolean
  className?: string
}) {
  const resolved = muted ? 'neutral' : (tone ?? toneForScore(score))
  return (
    <div
      role="meter"
      aria-valuemin={0}
      aria-valuemax={1}
      aria-valuenow={score}
      aria-label={`Score ${formatScore(score)}`}
      className={cn('h-1.5 w-full overflow-hidden rounded-full bg-muted', className)}
    >
      <div
        className={cn('h-full w-full origin-left rounded-full transition-transform duration-500 ease-out', FILL[resolved], muted && 'opacity-50')}
        style={{ transform: `scaleX(${Math.min(1, Math.max(0, score))})` }}
      />
    </div>
  )
}

export function ScoreValue({ score, className }: { score: number | null | undefined; className?: string }) {
  return <span className={cn('font-mono tabular-nums', className)}>{formatScore(score)}</span>
}
