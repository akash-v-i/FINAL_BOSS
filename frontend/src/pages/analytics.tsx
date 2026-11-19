import { Link } from 'react-router-dom'
import { BarChart3 } from 'lucide-react'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Skeleton } from '@/components/ui/skeleton'
import { EmptyState, PageHeader } from '@/components/page-header'
import { useAnalytics } from '@/api/hooks'
import { MODULE_INFO } from '@/moduleInfo'
import { cn } from '@/lib/utils'

function Tile({ label, value, note }: { label: string; value: number | string; note?: string }) {
  return (
    <Card>
      <CardContent className="space-y-1 pt-6">
        <p className="text-sm text-muted-foreground">{label}</p>
        <p className="text-3xl font-semibold tracking-tight tabular-nums">{value}</p>
        {note ? <p className="text-xs text-muted-foreground">{note}</p> : null}
      </CardContent>
    </Card>
  )
}

const FEEDBACK_LABEL: Record<string, string> = {
  false_positive: 'Marked as a false alarm',
  missed_attack: 'Marked as a missed attack',
  correct: 'Confirmed correct',
}

export default function AnalyticsPage() {
  const { data, isPending, isError } = useAnalytics()

  if (isPending) return <Skeleton className="h-96 w-full" />
  if (isError || !data) {
    return (
      <EmptyState icon={<BarChart3 />} title="Analytics could not be loaded">
        The API did not answer.
      </EmptyState>
    )
  }

  const peak = Math.max(1, ...data.daily.map((d) => d.allow + d.flag + d.block))
  const flagged = Object.entries(data.detector_flags).sort((a, b) => b[1] - a[1])
  const topFlag = Math.max(1, ...flagged.map(([, n]) => n))
  const feedbackTotal = Object.values(data.feedback).reduce((a, b) => a + b, 0)

  return (
    <div className="space-y-6">
      <PageHeader title="Analytics" description="What the gateway has seen, computed from the stored scans. Nothing here is estimated." />

      {data.total === 0 ? (
        <Card>
          <EmptyState icon={<BarChart3 />} title="No scans yet" action={undefined}>
            Scan a file and its result will show up here. <Link to="/dashboard" className="underline underline-offset-4">Go to the console</Link>.
          </EmptyState>
        </Card>
      ) : (
        <>
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <Tile label="Scans" value={data.total} />
            <Tile label="Blocked" value={data.by_decision.block ?? 0} />
            <Tile label="Flagged" value={data.by_decision.flag ?? 0} />
            <Tile label="Sanitized copies" value={data.sanitized_copies} note="Made from flagged or blocked files" />
          </div>

          <Card>
            <CardHeader>
              <CardTitle>Scans per day</CardTitle>
              <CardDescription>The last 14 days. Each bar splits into allowed, flagged and blocked.</CardDescription>
            </CardHeader>
            <CardContent>
              <div className="flex h-40 items-end gap-1.5" role="img" aria-label="Daily scan counts by decision">
                {data.daily.map((d) => {
                  const total = d.allow + d.flag + d.block
                  return (
                    <div key={d.day} className="flex h-full flex-1 flex-col justify-end" title={`${d.day}: ${total} scans`}>
                      <div className="flex flex-col-reverse overflow-hidden rounded-sm" style={{ height: `${(total / peak) * 100}%` }}>
                        <div className="bg-foreground/25" style={{ flexGrow: d.allow }} />
                        <div className="bg-flag" style={{ flexGrow: d.flag }} />
                        <div className="bg-block" style={{ flexGrow: d.block }} />
                      </div>
                    </div>
                  )
                })}
              </div>
              <div className="mt-2 flex justify-between text-xs text-muted-foreground">
                <span>{data.daily[0]?.day}</span>
                <span>{data.daily[data.daily.length - 1]?.day}</span>
              </div>
              <ul className="mt-3 flex flex-wrap gap-x-5 gap-y-1 text-sm text-muted-foreground">
                {[
                  ['Allowed', 'bg-foreground/25'],
                  ['Flagged', 'bg-flag'],
                  ['Blocked', 'bg-block'],
                ].map(([label, tone]) => (
                  <li key={label} className="flex items-center gap-2">
                    <span aria-hidden className={cn('size-3 rounded-sm', tone)} />
                    {label}
                  </li>
                ))}
              </ul>
            </CardContent>
          </Card>

          <div className="grid gap-6 lg:grid-cols-2">
            <Card>
              <CardHeader>
                <CardTitle>What raised the alarm</CardTitle>
                <CardDescription>Scans in which each detector scored 0.5 or more.</CardDescription>
              </CardHeader>
              <CardContent>
                {flagged.length === 0 ? (
                  <p className="text-sm text-muted-foreground">No detector has scored above 0.5 yet.</p>
                ) : (
                  <ul className="space-y-3">
                    {flagged.map(([name, count]) => (
                      <li key={name} className="space-y-1">
                        <div className="flex justify-between text-sm">
                          <span>{MODULE_INFO[name]?.short ?? name}</span>
                          <span className="font-mono tabular-nums">{count}</span>
                        </div>
                        <div className="h-1.5 overflow-hidden rounded-full bg-muted">
                          <div className="h-full origin-left rounded-full bg-foreground/60" style={{ width: `${(count / topFlag) * 100}%` }} />
                        </div>
                      </li>
                    ))}
                  </ul>
                )}
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>Reviewer feedback</CardTitle>
                <CardDescription>
                  Corrections from the result page. Text from corrected scans is added to the text classifier&apos;s training data the next time it is retrained.
                </CardDescription>
              </CardHeader>
              <CardContent>
                {feedbackTotal === 0 ? (
                  <p className="text-sm text-muted-foreground">No feedback yet. Use the buttons on a result page when a verdict looks wrong.</p>
                ) : (
                  <dl className="divide-y text-sm">
                    {Object.entries(data.feedback).map(([verdict, count]) => (
                      <div key={verdict} className="flex justify-between py-2">
                        <dt className="text-muted-foreground">{FEEDBACK_LABEL[verdict] ?? verdict}</dt>
                        <dd className="font-mono tabular-nums">{count}</dd>
                      </div>
                    ))}
                  </dl>
                )}
              </CardContent>
            </Card>
          </div>
        </>
      )}
    </div>
  )
}
