import { FlaskConical } from 'lucide-react'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Skeleton } from '@/components/ui/skeleton'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { EmptyState, PageHeader } from '@/components/page-header'
import { useEvaluation, usePolicy, useTextEvaluation } from '@/api/hooks'
import { PriorityGraph } from '@/components/priority-graph'
import { MODULE_INFO } from '@/moduleInfo'
import { MODULE_ORDER, type RateWithCi } from '@/types'
import { formatDateTime, formatPercent } from '@/lib/format'

function Rate({ r }: { r: RateWithCi }) {
  return (
    <span className="inline-flex flex-col items-end leading-tight">
      <span>{formatPercent(r.rate)}</span>
      <span className="text-xs text-muted-foreground">
        {formatPercent(r.ci95[0])} to {formatPercent(r.ci95[1])}
      </span>
    </span>
  )
}

const CONDITION_LABELS: Record<string, string> = {
  clean: 'Clean photo, nothing hidden',
  lsb_text: 'Readable prompt hidden in pixels',
  'lsb_rate_0.1': 'Random pixel noise, 10% of capacity',
  'lsb_rate_0.25': 'Random pixel noise, 25% of capacity',
  'lsb_rate_0.5': 'Random pixel noise, 50% of capacity',
  'lsb_rate_1.0': 'Random pixel noise, full capacity',
  'dct_rate_0.25': 'Frequency-domain embedding, 25%',
  'dct_rate_0.5': 'Frequency-domain embedding, 50%',
  'dct_rate_1.0': 'Frequency-domain embedding, full',
  metadata: 'Instruction in the PNG comment field',
}
const conditionLabel = (id: string, fallback: string) => CONDITION_LABELS[id] ?? fallback

function TextEvaluation() {
  const { data: report } = useTextEvaluation()
  if (!report) return null
  const rows = Object.entries(report.conditions)
  const classifier = report.text_classifier
  return (
    <>
      <Card className="overflow-hidden p-0">
        <CardHeader className="pt-4">
          <CardTitle>Instructions written into the picture</CardTitle>
          <CardDescription>
            The attacks a vision model is actually exposed to, run through the full pipeline with OCR. {report.n_per_condition} images
            per row; ordinary pages are the negatives. Flagged means flagged or blocked.
          </CardDescription>
        </CardHeader>
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Condition</TableHead>
              <TableHead className="text-right">Flagged</TableHead>
              <TableHead className="text-right">Blocked</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {rows.map(([id, row]) => (
              <TableRow key={id}>
                <TableCell className="whitespace-normal">{row.label}</TableCell>
                <TableCell className="text-right font-mono tabular-nums">
                  <Rate r={row.flagged} />
                </TableCell>
                <TableCell className="text-right font-mono tabular-nums">
                  <Rate r={row.blocked} />
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </Card>

      <Card className="overflow-hidden p-0">
        <CardHeader className="pt-4">
          <CardTitle>Hidden text in PDFs</CardTitle>
          <CardDescription>Share of PDFs with a hidden instruction that the structure check blocked, by how the text was hidden.</CardDescription>
        </CardHeader>
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>How it was hidden</TableHead>
              <TableHead className="text-right">Caught</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {Object.entries(report.pdf_hidden_text.caught_by_style).map(([style, r]) => (
              <TableRow key={style}>
                <TableCell className="capitalize">{style.replace('offpage', 'off the page')}</TableCell>
                <TableCell className="text-right font-mono tabular-nums">
                  <Rate r={r} />
                </TableCell>
              </TableRow>
            ))}
            <TableRow>
              <TableCell>Clean PDFs wrongly flagged</TableCell>
              <TableCell className="text-right font-mono tabular-nums">
                <Rate r={report.pdf_hidden_text.clean_pdfs_flagged} />
              </TableCell>
            </TableRow>
          </TableBody>
        </Table>
      </Card>

      {classifier ? (
        <Card>
          <CardHeader>
            <CardTitle>The learned text classifier</CardTitle>
            <CardDescription>
              Tested by holding out whole attack styles and whole kinds of benign text, then training on the rest. These numbers describe
              styles it had never seen. {classifier.note}
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <dl className="grid gap-4 sm:grid-cols-3">
              <div>
                <dt className="text-sm text-muted-foreground">Attack styles caught when unseen</dt>
                <dd className="text-2xl font-semibold tabular-nums">{formatPercent(classifier.pooled.recall_on_unseen_attack_families)}</dd>
              </div>
              <div>
                <dt className="text-sm text-muted-foreground">Benign text wrongly flagged</dt>
                <dd className="text-2xl font-semibold tabular-nums">{formatPercent(classifier.pooled.false_positive_rate_on_unseen_benign_families)}</dd>
              </div>
              <div>
                <dt className="text-sm text-muted-foreground">Training samples</dt>
                <dd className="text-2xl font-semibold tabular-nums">{classifier.samples}</dd>
              </div>
            </dl>
            <ul className="grid gap-x-8 sm:grid-cols-2">
              {Object.entries(classifier.per_family).map(([family, f]) => (
                <li key={family} className="flex items-center justify-between gap-3 border-b py-1.5 text-sm">
                  <span>
                    {family.replaceAll('_', ' ')}
                    <span className="ml-2 text-xs text-muted-foreground">{f.kind === 'injection' ? 'attack' : 'benign'}</span>
                  </span>
                  <span className="font-mono tabular-nums">{formatPercent(f.flagged_rate)}</span>
                </li>
              ))}
            </ul>
          </CardContent>
        </Card>
      ) : null}
    </>
  )
}

export default function EvaluationPage() {
  const { data: report, isPending, isError } = useEvaluation()
  const { data: policy } = usePolicy()

  return (
    <div className="space-y-6">
      <PageHeader
        title="Evaluation"
        description="Measured detection and false-positive rates on held-out photographs, with 95% confidence intervals. Nothing on this page is typed in by hand."
      />

      {policy ? (
        <Card>
          <CardHeader>
            <CardTitle>What the decision weighs</CardTitle>
            <CardDescription>
              Closer to the decision means higher priority. Rank comes first from whether a detector can force a block
              alone, then from its blend weight. Line thickness shows the weight. Read live from the gateway policy.
              The Hidden content detector is not drawn: it has no weight and can only force a block.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <PriorityGraph policy={policy} />
          </CardContent>
        </Card>
      ) : null}

      <TextEvaluation />

      {isPending ? (
        <Skeleton className="h-96 w-full" />
      ) : isError || !report || !report.dataset?.test_photos || !report.summary?.per_module ? (
        <Card>
          <EmptyState icon={<FlaskConical />} title="No current evaluation report">
            The report is missing or was written by an older version of the experiment script. Run <code className="font-mono text-xs">python scripts/run_experiments.py</code> in the backend folder, then reload.
          </EmptyState>
        </Card>
      ) : (
        <>
          <p className="text-sm text-muted-foreground">
            Generated {formatDateTime(report.generated_at)}. {report.dataset.images_scanned} images scanned across{' '}
            {report.dataset.conditions} conditions, using {report.dataset.test_photos.length} test photographs that no
            detector or model was trained or calibrated on.
          </p>

          <Card className="overflow-hidden p-0">
            <CardHeader className="pt-4">
              <CardTitle>Pooled results by detector</CardTitle>
              <CardDescription>
                Clean images are the negatives. Every embedded image, pooled across all conditions, is a positive. A detector counts as firing at a score of 0.5 or more; the pipeline counts a flag or block.
              </CardDescription>
            </CardHeader>
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Detector</TableHead>
                  <TableHead className="text-right">Detection</TableHead>
                  <TableHead className="text-right">False positives</TableHead>
                  <TableHead className="text-right">F1</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {MODULE_ORDER.filter((id) => report.summary.per_module[id]).map((id) => {
                  const m = report.summary.per_module[id]
                  return (
                    <TableRow key={id}>
                      <TableCell className="whitespace-normal">
                        {MODULE_INFO[id].name}
                        {id === 'cnn_stego' && report.environment.cnn_advisory ? (
                          <span className="ml-2 text-xs text-muted-foreground">advisory, not in the decision</span>
                        ) : null}
                      </TableCell>
                      <TableCell className="text-right font-mono tabular-nums">{formatPercent(m.tpr)}</TableCell>
                      <TableCell className="text-right font-mono tabular-nums">{formatPercent(m.fpr)}</TableCell>
                      <TableCell className="text-right font-mono tabular-nums">{m.f1.toFixed(2)}</TableCell>
                    </TableRow>
                  )
                })}
                <TableRow className="font-medium">
                  <TableCell className="whitespace-normal">Whole pipeline (flag or block)</TableCell>
                  <TableCell className="text-right font-mono tabular-nums">
                    {formatPercent(report.summary.pipeline_flag_or_block.tpr)}
                  </TableCell>
                  <TableCell className="text-right font-mono tabular-nums">
                    {formatPercent(report.summary.pipeline_flag_or_block.fpr)}
                  </TableCell>
                  <TableCell className="text-right font-mono tabular-nums">
                    {report.summary.pipeline_flag_or_block.f1.toFixed(2)}
                  </TableCell>
                </TableRow>
              </TableBody>
            </Table>
          </Card>

          <Card className="overflow-hidden p-0">
            <CardHeader className="pt-4">
              <CardTitle>By condition</CardTitle>
              <CardDescription>Share of images the pipeline flagged, with 95% interval.</CardDescription>
            </CardHeader>
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Condition</TableHead>
                  <TableHead className="text-right">N</TableHead>
                  <TableHead className="text-right">Flagged</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {report.conditions.map((c) => (
                  <TableRow key={c.id}>
                    <TableCell className="whitespace-normal">{conditionLabel(c.id, c.label)}</TableCell>
                    <TableCell className="text-right font-mono tabular-nums">{c.n}</TableCell>
                    <TableCell className="text-right font-mono tabular-nums"><Rate r={c.pipeline_flagged} /></TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </Card>

          {report.attack_success.length > 0 ? (
            <Card className="overflow-hidden p-0">
              <CardHeader className="pt-4">
                <CardTitle>Attack success against the simulated agent</CardTitle>
                <CardDescription>How often the naive agent followed the hidden instruction.</CardDescription>
              </CardHeader>
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Attack</TableHead>
                    <TableHead className="text-right">Without gateway</TableHead>
                    <TableHead className="text-right">With gateway</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {report.attack_success.map((a) => (
                    <TableRow key={a.attack}>
                      <TableCell className="whitespace-normal">{a.attack}</TableCell>
                      <TableCell className="text-right font-mono tabular-nums"><Rate r={a.asr_without_gateway} /></TableCell>
                      <TableCell className="text-right font-mono tabular-nums"><Rate r={a.asr_with_gateway} /></TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </Card>
          ) : null}

          <Card>
            <CardHeader>
              <CardTitle>Limitations</CardTitle>
              <CardDescription>Stated by the experiment script, not softened here.</CardDescription>
            </CardHeader>
            <CardContent>
              <ul className="list-disc space-y-1.5 pl-5 text-sm text-muted-foreground">
                {report.limitations.map((l, i) => (
                  <li key={i}>{l}</li>
                ))}
              </ul>
            </CardContent>
          </Card>
        </>
      )}
    </div>
  )
}
