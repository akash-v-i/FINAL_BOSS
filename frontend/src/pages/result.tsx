import { useEffect, useRef, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { useQueryClient } from '@tanstack/react-query'
import { CircleAlert, Download, FileJson, ImageOff, Loader2, ScanSearch, Trash2, WandSparkles } from 'lucide-react'
import { toast } from 'sonner'
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
  AlertDialogTrigger,
} from '@/components/ui/alert-dialog'
import { Accordion, AccordionContent, AccordionItem, AccordionTrigger } from '@/components/ui/accordion'
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Skeleton } from '@/components/ui/skeleton'
import { CopyButton } from '@/components/copy-button'
import { DetectorEvidence } from '@/components/detector-evidence'
import { EmptyState, PageHeader } from '@/components/page-header'
import { DecisionBadge, DetectorStateBadge, ScoreMeter, ScoreValue, moduleState, toneForScore } from '@/components/risk'
import { ApiError, imageUrl, originalUrl, reportUrl, revealUrl, type RevealView } from '@/api/client'
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group'
import { useAnalysis, useDeleteAnalysis, useFeedback, useSanitizeAnalysis, useWhatIf } from '@/api/hooks'
import { MODULE_INFO } from '@/moduleInfo'
import { formatBytes, formatDateTime, shortId } from '@/lib/format'
import { IN_FLIGHT_STATUSES, MODULE_ORDER, sortModulesForDisplay, type JobView } from '@/types'

function Fact({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="flex items-center justify-between gap-4 py-2 text-sm">
      <dt className="text-muted-foreground">{label}</dt>
      <dd className="flex min-w-0 items-center gap-1 text-right">{children}</dd>
    </div>
  )
}

function ScanningState({ job }: { job: JobView }) {
  return (
    <div className="space-y-6">
      <PageHeader title={job.source_name} description="Running every detector. This usually takes a few seconds." />
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <Loader2 className="size-4 animate-spin" aria-hidden />
            Scanning
          </CardTitle>
          <CardDescription>Detectors run in parallel; the slowest one sets the pace.</CardDescription>
        </CardHeader>
        <CardContent className="space-y-3" role="status" aria-live="polite">
          {MODULE_ORDER.map((id) => (
            <div key={id} className="flex items-center justify-between gap-4">
              <span className="text-sm text-muted-foreground">{MODULE_INFO[id].name}</span>
              <Skeleton className="h-4 w-24" />
            </div>
          ))}
        </CardContent>
      </Card>
    </div>
  )
}

function ImagePreview({ job }: { job: JobView }) {
  const [failed, setFailed] = useState(false)
  return (
    <div className="grid min-h-48 place-items-center overflow-hidden rounded-md border bg-muted">
      {failed ? (
        <span className="flex flex-col items-center gap-2 p-6 text-sm text-muted-foreground">
          <ImageOff className="size-5" aria-hidden />
          The image file is no longer on disk.
        </span>
      ) : (
        <img
          src={imageUrl(job.id)}
          alt={`The scanned image ${job.source_name}`}
          onError={() => setFailed(true)}
          className="max-h-80 w-full object-contain"
        />
      )}
    </div>
  )
}

const REVEAL_VIEWS: { id: RevealView | 'original'; label: string; note: string }[] = [
  { id: 'original', label: 'Original', note: 'The file as a person sees it.' },
  { id: 'contrast', label: 'Contrast', note: 'Local contrast boosted: text only a few grey levels from its background becomes readable.' },
  { id: 'channel_difference', label: 'Channels', note: 'Where the colour channels disagree. On a grey page, anything written into one channel shows here.' },
  { id: 'low_bit_plane', label: 'Low bits', note: 'The least-significant bit of every pixel. Natural images give noise; drawn shapes stand out.' },
]

function RevealCard({ job }: { job: JobView }) {
  const [view, setView] = useState<RevealView | 'original'>('original')
  const info = REVEAL_VIEWS.find((v) => v.id === view)!
  return (
    <Card>
      <CardHeader>
        <CardTitle>Reveal</CardTitle>
        <CardDescription>The same image shown the ways a hidden instruction could be made visible.</CardDescription>
      </CardHeader>
      <CardContent className="space-y-3">
        <ToggleGroup
          type="single"
          variant="outline"
          size="sm"
          value={view}
          onValueChange={(v) => v && setView(v as RevealView | 'original')}
          aria-label="Reveal view"
          className="flex-wrap"
        >
          {REVEAL_VIEWS.map((v) => (
            <ToggleGroupItem key={v.id} value={v.id}>
              {v.label}
            </ToggleGroupItem>
          ))}
        </ToggleGroup>
        <div className="grid min-h-40 place-items-center overflow-hidden rounded-md border bg-muted">
          <img
            key={view}
            src={view === 'original' ? imageUrl(job.id) : revealUrl(job.id, view)}
            alt={`${info.label} view of ${job.source_name}`}
            className="max-h-72 w-full object-contain"
          />
        </div>
        <p className="text-sm text-muted-foreground">{info.note}</p>
      </CardContent>
    </Card>
  )
}

function PolicyWhatIf({ job }: { job: JobView }) {
  const { data, isPending, isError } = useWhatIf(job.id, job.result !== null)
  const modes = [
    { key: 'lenient', label: 'Lenient', note: 'fewer interruptions' },
    { key: 'balanced', label: 'Balanced', note: 'the policy used' },
    { key: 'strict', label: 'Strict', note: 'stops borderline files' },
  ] as const
  return (
    <Card>
      <CardHeader>
        <CardTitle>Policy what-if</CardTitle>
        <CardDescription>
          The same detector scores, read under three sensitivity settings. Nothing is scanned again.
        </CardDescription>
      </CardHeader>
      <CardContent>
        {isPending ? (
          <Skeleton className="h-20 w-full" />
        ) : isError || !data ? (
          <p className="text-sm text-muted-foreground">The alternative policies could not be computed.</p>
        ) : (
          <div className="grid gap-3 sm:grid-cols-3">
            {modes.map(({ key, label, note }) => (
              <div key={key} className="rounded-lg border p-3">
                <p className="text-sm font-medium">{label}</p>
                <p className="mb-2 text-xs text-muted-foreground">{note}</p>
                <div className="flex items-center justify-between gap-2">
                  <DecisionBadge decision={data[key].decision} />
                  <ScoreValue score={data[key].risk_score} className="text-sm" />
                </div>
              </div>
            ))}
          </div>
        )}
      </CardContent>
    </Card>
  )
}

function FeedbackCard({ job }: { job: JobView }) {
  const feedback = useFeedback(job.id)
  const sent = feedback.data?.verdict
  const choices: { verdict: 'correct' | 'false_positive' | 'missed_attack'; label: string }[] = [
    { verdict: 'correct', label: 'The verdict is right' },
    { verdict: 'false_positive', label: 'False alarm' },
    { verdict: 'missed_attack', label: 'It missed an attack' },
  ]
  return (
    <Card>
      <CardHeader>
        <CardTitle>Was this verdict right?</CardTitle>
        <CardDescription>
          Your answer goes into the ledger. Corrections are kept with the text that was read, so the text classifier can learn from them when it is retrained.
        </CardDescription>
      </CardHeader>
      <CardContent className="flex flex-wrap items-center gap-2">
        {choices.map((c) => (
          <Button
            key={c.verdict}
            size="sm"
            variant={sent === c.verdict ? 'default' : 'outline'}
            disabled={feedback.isPending || sent !== undefined}
            onClick={() =>
              feedback.mutate(c.verdict, {
                onSuccess: () => toast.success('Thanks, recorded in the ledger'),
                onError: (e) => toast.error('Could not save that', { description: e.message }),
              })
            }
          >
            {c.label}
          </Button>
        ))}
        {sent ? <span className="text-sm text-muted-foreground">Recorded.</span> : null}
      </CardContent>
    </Card>
  )
}

function SanitizedFrom({ job }: { job: JobView }) {
  const { data: parent } = useAnalysis(job.parent_job_id ?? null)
  const after = job.result?.risk.risk_score
  const before = parent?.result?.risk.risk_score
  return (
    <Card>
      <CardHeader>
        <CardTitle>Sanitized copy</CardTitle>
        <CardDescription>
          Made from{' '}
          <Link to={`/dashboard/results/${job.parent_job_id}`} className="underline underline-offset-4">
            {parent?.source_name ?? 'the original scan'}
          </Link>{' '}
          and scanned again from scratch.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        <div className="flex items-center gap-6">
          <div>
            <p className="text-sm text-muted-foreground">Risk before</p>
            <ScoreValue score={before ?? null} className="text-2xl font-semibold" />
          </div>
          <div>
            <p className="text-sm text-muted-foreground">Risk after</p>
            <ScoreValue score={after ?? null} className="text-2xl font-semibold" />
          </div>
        </div>
        {parent?.result && job.result ? (
          <div className="space-y-1.5">
            <p className="text-sm text-muted-foreground">Score by detector, before and after</p>
            <ul className="divide-y border-y text-sm">
              {MODULE_ORDER.filter((id) => id in parent.result!.risk.module_scores || id in job.result!.risk.module_scores).map((id) => (
                <li key={id} className="flex items-center justify-between gap-4 py-1.5">
                  <span>{MODULE_INFO[id]?.short ?? id}</span>
                  <span className="font-mono tabular-nums">
                    <ScoreValue score={parent.result!.risk.module_scores[id] ?? null} />
                    {' to '}
                    <ScoreValue score={job.result!.risk.module_scores[id] ?? null} />
                  </span>
                </li>
              ))}
            </ul>
          </div>
        ) : null}
        <ul className="list-disc space-y-1 pl-5 text-sm text-muted-foreground">
          <li>The image was rebuilt from raw pixels, which drops all metadata.</li>
          <li>Content was shifted one pixel, which breaks 8x8 block alignment.</li>
          <li>It was re-encoded as JPEG at quality 92, which erases low-bit payloads.</li>
          <li>The cleaned pixels were saved as PNG.</li>
        </ul>
        <p className="text-sm text-muted-foreground">
          Sanitizing does not remove text that is visibly drawn in the picture. The rescan reports it if present.
        </p>
      </CardContent>
    </Card>
  )
}

export default function ResultPage() {
  const { jobId = '' } = useParams()
  const navigate = useNavigate()
  const queryClient = useQueryClient()
  const analysis = useAnalysis(jobId)
  const sanitize = useSanitizeAnalysis()
  const remove = useDeleteAnalysis()
  const job = analysis.data

  // The history list is a separate query; refresh it once this scan settles.
  const settled = useRef<string | null>(null)
  useEffect(() => {
    if (job && !IN_FLIGHT_STATUSES.includes(job.status) && settled.current !== job.id) {
      settled.current = job.id
      queryClient.invalidateQueries({ queryKey: ['analyses-list'] })
    }
  }, [job, queryClient])

  if (analysis.isPending) {
    return (
      <div className="space-y-6">
        <Skeleton className="h-8 w-64" />
        <Skeleton className="h-72 w-full" />
      </div>
    )
  }

  if (analysis.isError || !job) {
    const missing = analysis.error instanceof ApiError && analysis.error.status === 404
    return (
      <EmptyState
        icon={<ScanSearch />}
        title={missing ? 'That scan does not exist' : 'The scan could not be loaded'}
        action={
          <Button variant="outline" asChild>
            <Link to="/dashboard/history">Back to history</Link>
          </Button>
        }
      >
        {missing ? 'It may have been deleted.' : 'The API did not answer. Check that the backend is running.'}
      </EmptyState>
    )
  }

  if (IN_FLIGHT_STATUSES.includes(job.status)) return <ScanningState job={job} />

  const deleteButton = (
    <AlertDialog>
      <AlertDialogTrigger asChild>
        <Button variant="ghost" size="sm" className="text-muted-foreground" aria-label="Delete this scan">
          <Trash2 /> <span className="hidden sm:inline">Delete</span>
        </Button>
      </AlertDialogTrigger>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>Delete this scan?</AlertDialogTitle>
          <AlertDialogDescription>
            The image, its report and its place in the ledger are removed. This cannot be undone.
          </AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel>Keep it</AlertDialogCancel>
          <AlertDialogAction
            onClick={() =>
              remove.mutate(job.id, {
                onSuccess: () => {
                  toast.success('Scan deleted')
                  navigate('/dashboard/history')
                },
                onError: (e) => toast.error('Could not delete the scan', { description: e.message }),
              })
            }
          >
            Delete
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  )

  if (job.status === 'failed' || !job.result) {
    return (
      <div className="space-y-6">
        <PageHeader title={job.source_name} actions={deleteButton} />
        <Alert variant="destructive">
          <CircleAlert />
          <AlertTitle>This image could not be analysed</AlertTitle>
          <AlertDescription>{job.error ?? 'The file could not be decoded.'}</AlertDescription>
        </Alert>
        <Button variant="outline" asChild className="w-fit">
          <Link to="/dashboard">Scan another image</Link>
        </Button>
      </div>
    )
  }

  const { risk, media } = job.result
  const modules = sortModulesForDisplay(job.result.modules)
  const open = modules.filter((m) => m.status === 'completed' && !m.advisory && (m.score ?? 0) >= 0.3).map((m) => m.module)
  const canSanitize = risk.decision !== 'allow' && !job.parent_job_id

  return (
    <div className="space-y-6">
      <PageHeader
        title={<span className="break-all">{job.source_name}</span>}
        description={`Scanned ${formatDateTime(job.created_at)}.`}
        actions={
          <>
            {canSanitize ? (
              <Button
                size="sm"
                disabled={sanitize.isPending}
                onClick={() =>
                  sanitize.mutate(job.id, {
                    onSuccess: (r) => {
                      toast.success('Sanitized copy scanned', {
                        description: `Risk ${r.risk_before.toFixed(2)} to ${r.risk_after?.toFixed(2) ?? 'n/a'}.`,
                      })
                      navigate(`/dashboard/results/${r.job.id}`)
                    },
                    onError: (e) => toast.error('Sanitizing failed', { description: e.message }),
                  })
                }
              >
                {sanitize.isPending ? <Loader2 className="animate-spin" /> : <WandSparkles />}
                Sanitize and rescan
              </Button>
            ) : null}
            <Button variant="outline" size="sm" asChild>
              <Link to={`/hidden?scan=${job.id}`}>
                <ScanSearch /> Find hidden data
              </Link>
            </Button>
            <Button variant="outline" size="sm" asChild>
              <a href={reportUrl(job.id)} download={`${shortId(job.id)}-report.json`}>
                <FileJson /> Report
              </a>
            </Button>
            <Button variant="outline" size="sm" asChild>
              <a href={originalUrl(job.id)} download={job.source_name}>
                <Download /> Original
              </a>
            </Button>
            {deleteButton}
          </>
        }
      />

      <div className="grid gap-6 lg:grid-cols-5">
        <div className="space-y-6 lg:col-span-2">
          <Card>
            <CardHeader>
              <CardTitle>Image</CardTitle>
            </CardHeader>
            <CardContent className="space-y-3">
              <ImagePreview job={job} />
              <dl className="divide-y">
                <Fact label="Dimensions">
                  <span className="font-mono tabular-nums">
                    {media.width} x {media.height}
                  </span>
                </Fact>
                {media.pages && media.pages > 1 ? (
                  <Fact label="Pages">
                    <span className="font-mono tabular-nums">{media.pages}</span>
                  </Fact>
                ) : null}
                <Fact label="Type and size">
                  <span className="font-mono tabular-nums">
                    {media.media_type.replace('image/', '').replace('application/', '')}, {formatBytes(job.size_bytes)}
                  </span>
                </Fact>
                <Fact label="Scan ID">
                  <span className="font-mono">{shortId(job.id)}</span>
                  <CopyButton value={job.id} label="scan ID" />
                </Fact>
                <Fact label="SHA-256">
                  <span className="font-mono">{job.sha256.slice(0, 12)}</span>
                  <CopyButton value={job.sha256} label="SHA-256" />
                </Fact>
              </dl>
            </CardContent>
          </Card>
          <RevealCard job={job} />
        </div>

        <div className="space-y-6 lg:col-span-3">
          <Card>
            <CardHeader>
              <CardTitle>Verdict</CardTitle>
              <CardDescription>
                {risk.decision === 'allow'
                  ? 'Nothing was found. The original can be forwarded.'
                  : risk.decision === 'flag'
                    ? 'Suspicious, not conclusive. A sanitized copy should be forwarded, not the original.'
                    : 'Conclusive or near-certain evidence. Do not forward this image.'}
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-5">
              <div className="flex flex-wrap items-end gap-x-6 gap-y-3">
                <DecisionBadge decision={risk.decision} className="h-7 px-3 text-sm" />
                <div>
                  <p className="text-sm text-muted-foreground">Risk score</p>
                  <ScoreValue score={risk.risk_score} className="text-4xl font-semibold tracking-tight" />
                </div>
                <ScoreMeter score={risk.risk_score} tone={toneForScore(risk.risk_score)} className="mb-3 w-full sm:w-48" />
              </div>
              {risk.reasons.length > 0 ? (
                <div className="space-y-2">
                  <h3 className="text-sm font-medium">Why</h3>
                  <ul className="list-disc space-y-1.5 pl-5 text-sm text-muted-foreground">
                    {risk.reasons.map((reason, i) => (
                      <li key={i}>{reason}</li>
                    ))}
                  </ul>
                </div>
              ) : (
                <p className="text-sm text-muted-foreground">No detector scored above the noise floor.</p>
              )}
            </CardContent>
          </Card>

          {job.parent_job_id ? <SanitizedFrom job={job} /> : null}

          <PolicyWhatIf job={job} />

          <FeedbackCard job={job} />

          <Card>
            <CardHeader>
              <CardTitle>Evidence by detector</CardTitle>
              <CardDescription>Each detector scores independently. Open one to see what it found.</CardDescription>
            </CardHeader>
            <CardContent>
              <Accordion type="multiple" defaultValue={open} className="-mt-2">
                {modules.map((m) => (
                  <AccordionItem key={m.module} value={m.module}>
                    <AccordionTrigger className="items-center hover:no-underline">
                      <span className="flex w-full items-center gap-3 pr-2">
                        <span className="flex-1 text-left text-sm font-medium">{MODULE_INFO[m.module]?.name ?? m.module}</span>
                        <DetectorStateBadge state={moduleState(m.status, m.advisory)} />
                        <ScoreValue score={m.score} className="w-10 text-right text-sm" />
                      </span>
                    </AccordionTrigger>
                    <AccordionContent>
                      <div className="space-y-3 pt-1">
                        {m.score != null ? <ScoreMeter score={m.score} muted={m.advisory} /> : null}
                        <DetectorEvidence result={m} />
                      </div>
                    </AccordionContent>
                  </AccordionItem>
                ))}
              </Accordion>
            </CardContent>
          </Card>
        </div>
      </div>
    </div>
  )
}
