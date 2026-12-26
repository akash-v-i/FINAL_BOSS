import { Link, useParams } from 'react-router-dom'
import { Compass } from 'lucide-react'
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { DetectorStateBadge } from '@/components/risk'
import { EmptyState, PageHeader } from '@/components/page-header'
import { usePolicy } from '@/api/hooks'
import { MODULE_INFO } from '@/moduleInfo'
import { formatPercent } from '@/lib/format'

function Block({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>{title}</CardTitle>
      </CardHeader>
      <CardContent className="text-sm leading-relaxed text-muted-foreground">{children}</CardContent>
    </Card>
  )
}

export default function DetectorPage() {
  const { moduleId = '' } = useParams()
  const info = MODULE_INFO[moduleId]
  const { data: policy } = usePolicy()

  if (!info) {
    return (
      <EmptyState
        icon={<Compass />}
        title="Unknown detector"
        action={
          <Button variant="outline" size="sm" asChild>
            <Link to="/dashboard/policy">See all detectors</Link>
          </Button>
        }
      >
        There is no detector called {moduleId}.
      </EmptyState>
    )
  }

  const status = policy?.detectors.find((d) => d.name === info.id)
  const weight = policy?.weights[info.id]
  const cal = status?.calibration ?? null
  const num = (key: string) => (cal && typeof cal[key] === 'number' ? (cal[key] as number) : null)
  const content = policy?.content_match_detectors.includes(info.id)
  const statistical = policy?.statistical_detectors.includes(info.id)

  return (
    <div className="space-y-6">
      <PageHeader
        title={info.name}
        description={info.reads}
        actions={
          status ? (
            <DetectorStateBadge state={!status.available ? 'unavailable' : status.advisory ? 'advisory' : 'active'} />
          ) : null
        }
      />

      {status && !status.available ? (
        <Alert>
          <AlertTitle>Not running on this server</AlertTitle>
          <AlertDescription>{status.detail ?? 'No reason was reported.'}</AlertDescription>
        </Alert>
      ) : null}
      {status?.advisory ? (
        <Alert>
          <AlertTitle>Advisory only</AlertTitle>
          <AlertDescription>
            It runs and reports a score, but the score is left out of the decision because it did not clear the
            held-out calibration bar.
          </AlertDescription>
        </Alert>
      ) : null}

      <div className="grid gap-6 lg:grid-cols-3">
        <div className="space-y-6 lg:col-span-2">
          <Block title="How it works">{info.description}</Block>
          <Block title="What it cannot see">{info.blindSpot}</Block>
        </div>
        <div className="space-y-6">
          <Card>
            <CardHeader>
              <CardTitle>In the decision</CardTitle>
              <CardDescription>Read live from the gateway policy.</CardDescription>
            </CardHeader>
            <CardContent>
              <dl className="divide-y text-sm">
                <div className="flex justify-between py-2">
                  <dt className="text-muted-foreground">Technique</dt>
                  <dd className="max-w-[60%] text-right">{info.technique}</dd>
                </div>
                <div className="flex justify-between py-2">
                  <dt className="text-muted-foreground">Blend weight</dt>
                  <dd className="font-mono tabular-nums">{weight != null ? weight.toFixed(2) : 'n/a'}</dd>
                </div>
                <div className="flex justify-between py-2">
                  <dt className="text-muted-foreground">Can override alone</dt>
                  <dd>
                    {content
                      ? `Yes, at ${policy?.content_match_override.toFixed(2)}`
                      : statistical
                        ? `Yes, at ${policy?.statistical_override.toFixed(2)}`
                        : info.id === 'dct_analysis'
                          ? 'No, but a hit flags the file'
                          : 'No'}
                  </dd>
                </div>
                {num('val_tpr') != null ? (
                  <>
                    <div className="flex justify-between py-2">
                      <dt className="text-muted-foreground">Held-out detection</dt>
                      <dd className="font-mono tabular-nums">{formatPercent(num('val_tpr') ?? 0)}</dd>
                    </div>
                    <div className="flex justify-between py-2">
                      <dt className="text-muted-foreground">Held-out false positives</dt>
                      <dd className="font-mono tabular-nums">{formatPercent(num('val_fpr') ?? 0)}</dd>
                    </div>
                  </>
                ) : null}
              </dl>
            </CardContent>
          </Card>
        </div>
      </div>
    </div>
  )
}
