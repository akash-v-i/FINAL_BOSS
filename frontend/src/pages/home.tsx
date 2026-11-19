import { Link } from 'react-router-dom'
import {
  AudioWaveform,
  ArrowRight,
  Check,
  Layers,
  Network,
  ScanText,
  ShieldCheck,
  Tags,
  Upload,
  ChartNoAxesColumn,
  FileText,
} from 'lucide-react'
import type { ComponentType, SVGProps } from 'react'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { Wordmark, LogoMark } from '@/components/logo'
import { ThemeToggle } from '@/components/theme-toggle'
import { UserMenu } from '@/components/auth'
import { Reveal } from '@/components/reveal'
import { CountUp } from '@/components/count-up'
import { DecisionBadge, DetectorStateBadge, ScoreMeter, ScoreValue } from '@/components/risk'
import { useAnalysesList, useEvaluation, usePolicy } from '@/api/hooks'
import { imageUrl } from '@/api/client'
import { MODULE_INFO, MODULE_LIST } from '@/moduleInfo'
import { sortModulesForDisplay } from '@/types'
import { formatPercent, formatRelative } from '@/lib/format'
import { cn } from '@/lib/utils'

type Icon = ComponentType<SVGProps<SVGSVGElement>>

const MODULE_ICON: Record<string, Icon> = {
  ocr_injection: ScanText,
  metadata: Tags,
  statistical_stego: ChartNoAxesColumn,
  dct_analysis: AudioWaveform,
  cnn_stego: Network,
  pdf_structure: FileText,
}

/** Bento placement: wide cards for the two detectors that read content. */
const SPAN: Record<string, string> = {
  ocr_injection: 'lg:col-span-4',
  metadata: 'lg:col-span-2',
  statistical_stego: 'lg:col-span-2',
  dct_analysis: 'lg:col-span-2',
  cnn_stego: 'lg:col-span-2',
  pdf_structure: 'lg:col-span-2',
}

const lift =
  'transition-[transform,box-shadow] duration-200 ease-out hover:-translate-y-0.5 hover:shadow-[0_6px_16px_-8px_oklch(0_0_0/0.25)]'

function LiveFigure() {
  const { data, isPending, isError } = useAnalysesList()
  const job = (data?.jobs ?? []).find((j) => j.result && !j.parent_job_id)
  const result = job?.result

  let note = 'Loading.'
  if (isError) note = 'The API is not reachable. Start it with python -m uvicorn app.main:app --port 8000 in the backend folder.'
  else if (!isPending && !job) note = 'No scans yet. Scan an image and its result appears here.'
  else if (job) note = `Real response from this server, scanned ${formatRelative(job.created_at)}.`

  return (
    <Card className={cn('w-full', lift)}>
      <CardHeader>
        <CardTitle className="break-all">{job ? job.source_name : 'Latest scan'}</CardTitle>
        <CardDescription>{note}</CardDescription>
      </CardHeader>
      {job && result ? (
        <CardContent className="grid gap-5 sm:grid-cols-[minmax(0,200px)_1fr]">
          <div className="relative h-44 overflow-hidden rounded-md border bg-muted sm:h-full sm:min-h-52">
            <img
              src={imageUrl(job.id)}
              alt={`The scanned image ${job.source_name}`}
              className="size-full object-cover"
            />
            <div aria-hidden className="pointer-events-none absolute inset-x-0 top-0 h-3 bg-foreground/15 scan-beam" />
          </div>
          <div className="space-y-4">
          <div className="flex items-center gap-3">
            <DecisionBadge decision={result.risk.decision} />
            <span className="ml-auto text-sm text-muted-foreground">
              Risk <ScoreValue score={result.risk.risk_score} className="text-foreground" />
            </span>
          </div>
          <ul className="space-y-2.5">
            {sortModulesForDisplay(result.modules).map((m) => (
              <li key={m.module} className="grid grid-cols-[1fr_auto] items-center gap-x-3 gap-y-1 text-sm">
                <span className={m.advisory ? 'text-muted-foreground' : ''}>
                  {MODULE_INFO[m.module]?.short ?? m.module}
                  {m.advisory ? <span className="ml-2 text-xs text-muted-foreground">advisory</span> : null}
                </span>
                <ScoreValue score={m.score} />
                {m.score != null ? <ScoreMeter score={m.score} muted={m.advisory} className="col-span-2" /> : null}
              </li>
            ))}
          </ul>
          </div>
        </CardContent>
      ) : null}
    </Card>
  )
}

/** Four real numbers from the evaluation report, or nothing if there is no current report. */
function StatStrip() {
  const { data: report } = useEvaluation()
  const pipe = report?.summary?.pipeline_flag_or_block
  const images = report?.dataset?.images_scanned
  if (!pipe || images == null) return null

  const stats = [
    { value: images, decimals: 0, suffix: '', label: 'images scanned in the evaluation' },
    { value: pipe.tpr * 100, decimals: 0, suffix: '%', label: 'of embedded images flagged or blocked' },
    { value: pipe.fpr * 100, decimals: 0, suffix: '%', label: 'of clean images wrongly flagged' },
    { value: 6, decimals: 0, suffix: '', label: 'independent detectors across images and PDFs' },
  ]
  return (
    <Reveal>
      <dl className="grid grid-cols-2 gap-px overflow-hidden rounded-xl border bg-border lg:grid-cols-4">
        {stats.map((s) => (
          <div key={s.label} className="bg-card px-5 py-5">
            <dt className="order-2 text-sm text-muted-foreground">{s.label}</dt>
            <dd className="text-3xl font-semibold tracking-tight">
              <CountUp value={s.value} decimals={s.decimals} suffix={s.suffix} />
            </dd>
          </div>
        ))}
      </dl>
    </Reveal>
  )
}

const STEPS: { icon: Icon; title: string; body: string }[] = [
  { icon: Upload, title: 'Upload', body: 'An image, a PDF, a link or a prompt goes to the gateway before any model can read it.' },
  { icon: Layers, title: 'Detectors read it', body: 'Text, metadata, pixel bits, frequencies, a learned classifier and, for PDFs, the file structure each score it alone.' },
  { icon: ShieldCheck, title: 'One decision', body: 'Allow it, forward a sanitized copy, or block it. Every verdict is written to the ledger.' },
]

/** The pixel bit plane, with one flipped cell: what the statistical detector looks for. */
function BitPlane() {
  const flipped = new Set([13, 22, 27, 41, 50])
  return (
    <div aria-hidden className="grid w-32 grid-cols-8 gap-1">
      {Array.from({ length: 64 }, (_, i) => (
        <span key={i} className={cn('aspect-square rounded-[2px]', flipped.has(i) ? 'bg-foreground' : 'bg-muted')} />
      ))}
    </div>
  )
}

/** An 8x8 block of transform coefficients: energy sits in the low frequencies, top left. */
function CoefficientBlock() {
  return (
    <div aria-hidden className="grid w-32 grid-cols-8 gap-1">
      {Array.from({ length: 64 }, (_, i) => {
        const strength = 1 - ((i % 8) + Math.floor(i / 8)) / 14
        return <span key={i} className="aspect-square rounded-[2px] bg-foreground" style={{ opacity: 0.08 + strength * 0.8 }} />
      })}
    </div>
  )
}

/** Up to nine native-resolution crops, each scored, then averaged. */
function CropGrid() {
  return (
    <div aria-hidden className="grid w-32 grid-cols-3 gap-1">
      {Array.from({ length: 9 }, (_, i) => (
        <span key={i} className="relative aspect-square overflow-hidden rounded-[3px] border bg-muted">
          <span className="absolute inset-0 bg-foreground" style={{ opacity: 0.1 + ((i * 37) % 9) * 0.045 }} />
          <span className="absolute inset-1 rounded-[1px] border border-background/60" />
        </span>
      ))}
    </div>
  )
}

function Measured() {
  const { data: report, isPending, isError } = useEvaluation()
  const pipe = report?.summary?.pipeline_flag_or_block
  const dct = report?.summary?.per_module?.dct_analysis
  const cnn = report?.summary?.per_module?.cnn_stego

  return (
    <section className="space-y-4">
      <h2 className="text-xl font-semibold tracking-tight">What was measured</h2>
      {isPending ? (
        <p className="text-sm text-muted-foreground">Loading the evaluation report.</p>
      ) : isError || !pipe || !report?.summary?.per_module ? (
        <p className="text-sm text-muted-foreground">
          No current evaluation report. Run python scripts/run_experiments.py in the backend folder to produce one.
        </p>
      ) : (
        <div className="grid gap-6 lg:grid-cols-2">
          <Card className="overflow-hidden p-0">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Measure</TableHead>
                  <TableHead className="text-right">Result</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                <TableRow>
                  <TableCell className="whitespace-normal">Embedded images flagged or blocked</TableCell>
                  <TableCell className="text-right font-mono tabular-nums">{formatPercent(pipe.tpr)}</TableCell>
                </TableRow>
                <TableRow>
                  <TableCell className="whitespace-normal">Clean images wrongly flagged</TableCell>
                  <TableCell className="text-right font-mono tabular-nums">{formatPercent(pipe.fpr)}</TableCell>
                </TableRow>
                {dct ? (
                  <TableRow>
                    <TableCell className="whitespace-normal">Frequency-domain detector, detection rate</TableCell>
                    <TableCell className="text-right font-mono tabular-nums">{formatPercent(dct.tpr)}</TableCell>
                  </TableRow>
                ) : null}
                {cnn ? (
                  <TableRow>
                    <TableCell className="whitespace-normal">Learned classifier, clean crops wrongly flagged (advisory)</TableCell>
                    <TableCell className="text-right font-mono tabular-nums">{formatPercent(cnn.fpr)}</TableCell>
                  </TableRow>
                ) : null}
              </TableBody>
            </Table>
          </Card>
          <Alert className="self-start">
            <AlertTitle>The limit that matters</AlertTitle>
            <AlertDescription>
              Detection is strong for hidden readable text and metadata, and weak for low-rate pixel noise and the
              frequency-domain method. {report.limitations?.[0] ?? ''}{' '}
              <Link to="/dashboard/evaluation" className="underline underline-offset-4">
                Full evaluation
              </Link>
            </AlertDescription>
          </Alert>
        </div>
      )}
    </section>
  )
}

export default function HomePage() {
  const { data: policy } = usePolicy()

  return (
    <div className="min-h-svh overflow-x-clip bg-background">
      <header className="sticky top-0 z-20 border-b bg-background/95">
        <div className="mx-auto flex h-14 max-w-[1100px] items-center justify-between px-4 md:px-6">
          <Wordmark />
          <nav className="flex items-center gap-1.5">
            <Button variant="ghost" size="sm" asChild className="hidden sm:inline-flex">
              <Link to="/dashboard/demo">Attack demo</Link>
            </Button>
            <Button variant="ghost" size="sm" asChild>
              <Link to="/dashboard/evaluation">Evaluation</Link>
            </Button>
            <Button size="sm" asChild>
              <Link to="/dashboard">Open console</Link>
            </Button>
            <ThemeToggle />
            <UserMenu />
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-[1100px] space-y-14 px-4 pb-16 pt-10 md:px-6 md:pt-14">
        <section className="grid items-center gap-8 lg:grid-cols-[0.9fr_1.1fr]">
          <Reveal className="max-w-2xl space-y-5">
            <h1 className="text-4xl font-semibold tracking-tight text-balance md:text-5xl">
              Scan images before your model reads them
            </h1>
            <p className="max-w-[60ch] text-base text-muted-foreground">
              Aegis finds instructions hidden in pictures, in the text they draw, the metadata they carry and the pixels
              themselves, and decides whether to allow, sanitize or block each one.
            </p>
            <div className="flex flex-wrap gap-3">
              <Button asChild>
                <Link to="/dashboard">
                  Scan an image <ArrowRight />
                </Link>
              </Button>
              <Button variant="outline" asChild>
                <Link to="/dashboard/demo">See an attack succeed and fail</Link>
              </Button>
            </div>
            <ul className="grid gap-x-6 gap-y-2 pt-2 text-sm text-muted-foreground sm:grid-cols-2">
              {['Six independent detectors', 'Allow, sanitize or block', 'Hash-chained ledger of every scan', 'Sanitized copy rescanned from scratch'].map((f) => (
                <li key={f} className="flex items-center gap-2">
                  <Check className="size-3.5 shrink-0 text-foreground" aria-hidden /> {f}
                </li>
              ))}
            </ul>
          </Reveal>
          <Reveal delay={120}>
            <LiveFigure />
          </Reveal>
        </section>

        <StatStrip />

        <section className="space-y-5">
          <Reveal>
            <h2 className="text-xl font-semibold tracking-tight">How a scan works</h2>
          </Reveal>
          <div className="grid gap-4 md:grid-cols-3">
            {STEPS.map((step, i) => (
              <Reveal key={step.title} delay={i * 80}>
                <div className={cn('h-full rounded-xl border bg-card p-5', lift)}>
                  <span className="grid size-9 place-items-center rounded-md border bg-muted text-foreground">
                    <step.icon className="size-4" aria-hidden />
                  </span>
                  <h3 className="mt-4 text-base font-medium">
                    <span className="mr-2 font-mono text-sm text-muted-foreground">{i + 1}</span>
                    {step.title}
                  </h3>
                  <p className="mt-1.5 text-sm text-muted-foreground">{step.body}</p>
                </div>
              </Reveal>
            ))}
          </div>
        </section>

        <section className="space-y-5">
          <Reveal>
            <h2 className="text-xl font-semibold tracking-tight">Six detectors, one decision</h2>
          </Reveal>
          <div className="grid gap-4 lg:grid-cols-6">
            {MODULE_LIST.map((m, i) => {
              const status = policy?.detectors.find((d) => d.name === m.id)
              const Icon = MODULE_ICON[m.id]
              return (
                <Reveal key={m.id} delay={(i % 3) * 70} className={cn('h-full', SPAN[m.id])}>
                  <Link
                    to={`/dashboard/modules/${m.id}`}
                    className={cn(
                      'group flex h-full flex-col gap-4 rounded-xl border bg-card p-5 outline-none focus-visible:ring-3 focus-visible:ring-ring/50',
                      lift,
                    )}
                  >
                    <div className="flex items-start justify-between gap-3">
                      <span className="grid size-9 place-items-center rounded-md border bg-muted">
                        <Icon className="size-4" aria-hidden />
                      </span>
                      {status ? (
                        <DetectorStateBadge state={!status.available ? 'unavailable' : status.advisory ? 'advisory' : 'active'} />
                      ) : null}
                    </div>
                    <div className="space-y-1.5">
                      <h3 className="flex items-center gap-1.5 text-base font-medium">
                        {m.name}
                        <ArrowRight className="size-3.5 -translate-x-1 opacity-0 transition-[transform,opacity] duration-200 group-hover:translate-x-0 group-hover:opacity-100" aria-hidden />
                      </h3>
                      <p className="text-sm text-muted-foreground">{m.reads}</p>
                    </div>
                    {m.id === 'statistical_stego' ? <BitPlane /> : null}
                    {m.id === 'dct_analysis' ? <CoefficientBlock /> : null}
                    {m.id === 'cnn_stego' ? <CropGrid /> : null}
                    {policy ? (
                      <p className="flex items-center justify-between text-sm">
                        <span className="text-muted-foreground">Weight in the decision</span>
                        <span className="font-mono tabular-nums">
                          {status?.advisory ? 'not counted' : (policy.weights[m.id] ?? 0).toFixed(2)}
                        </span>
                      </p>
                    ) : null}
                    <p className="mt-auto border-t pt-3 text-sm text-muted-foreground">
                      <span className="font-medium text-foreground">Cannot see: </span>
                      {m.blindSpot}
                    </p>
                  </Link>
                </Reveal>
              )
            })}
          </div>
        </section>

        <Measured />

        <Reveal>
          <section className="flex flex-col items-start justify-between gap-5 rounded-xl border bg-card p-6 md:flex-row md:items-center md:p-8">
            <div className="space-y-1.5">
              <h2 className="text-xl font-semibold tracking-tight">Try it on your own image</h2>
              <p className="max-w-[55ch] text-sm text-muted-foreground">
                Upload a PNG or JPEG, or run a built-in sample, and see every detector&apos;s evidence.
              </p>
            </div>
            <div className="flex flex-wrap gap-3">
              <Button asChild>
                <Link to="/dashboard">
                  Open console <ArrowRight />
                </Link>
              </Button>
              <Button variant="outline" asChild>
                <Link to="/dashboard/policy">Read the policy</Link>
              </Button>
            </div>
          </section>
        </Reveal>
      </main>

      <footer className="border-t">
        <div className="mx-auto flex max-w-[1100px] flex-wrap items-center justify-between gap-3 px-4 py-6 text-sm text-muted-foreground md:px-6">
          <span className="inline-flex items-center gap-2">
            <LogoMark className="size-4" /> Aegis, a gateway for steganographic prompt injection
          </span>
          <nav className="flex gap-4">
            <Link to="/dashboard" className="hover:text-foreground">
              Console
            </Link>
            <Link to="/dashboard/evaluation" className="hover:text-foreground">
              Evaluation
            </Link>
            <Link to="/dashboard/policy" className="hover:text-foreground">
              Policy
            </Link>
          </nav>
        </div>
      </footer>
    </div>
  )
}
