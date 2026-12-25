import { Link } from 'react-router-dom'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Skeleton } from '@/components/ui/skeleton'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { DetectorStateBadge } from '@/components/risk'
import { EmptyState, PageHeader } from '@/components/page-header'
import { usePolicy } from '@/api/hooks'
import { MODULE_LIST } from '@/moduleInfo'
import { formatBytes } from '@/lib/format'

function Row({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div className="flex justify-between gap-4 py-2 text-sm">
      <dt className="text-muted-foreground">{label}</dt>
      <dd className="font-mono tabular-nums">{value}</dd>
    </div>
  )
}

export default function PolicyPage() {
  const { data: p, isPending, isError } = usePolicy()

  return (
    <div className="space-y-6">
      <PageHeader
        title="Policy"
        description="The rules the gateway applies to every scan. These values are read from the running server, not copied into the interface."
      />

      {isPending ? (
        <Skeleton className="h-80 w-full" />
      ) : isError || !p ? (
        <Card>
          <EmptyState title="Policy unavailable">The API did not answer.</EmptyState>
        </Card>
      ) : (
        <>
          <Card className="overflow-hidden p-0">
            <CardHeader className="pt-4">
              <CardTitle>Detectors</CardTitle>
              <CardDescription>Scores are blended by weight. Advisory detectors are shown but not counted.</CardDescription>
            </CardHeader>
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Detector</TableHead>
                  <TableHead>State</TableHead>
                  <TableHead className="text-right">Weight</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {MODULE_LIST.map((m) => {
                  const status = p.detectors.find((d) => d.name === m.id)
                  const state = !status?.available ? 'unavailable' : status.advisory ? 'advisory' : 'active'
                  return (
                    <TableRow key={m.id}>
                      <TableCell>
                        <Link to={`/dashboard/modules/${m.id}`} className="underline-offset-4 hover:underline">
                          {m.name}
                        </Link>
                      </TableCell>
                      <TableCell>
                        <DetectorStateBadge state={state} />
                      </TableCell>
                      <TableCell className="text-right font-mono tabular-nums">
                        {p.weights[m.id] === undefined ? 'overrides only' : p.weights[m.id].toFixed(2)}
                      </TableCell>
                    </TableRow>
                  )
                })}
              </TableBody>
            </Table>
          </Card>

          <div className="grid gap-6 md:grid-cols-2">
            <Card>
              <CardHeader>
                <CardTitle>Decision thresholds</CardTitle>
                <CardDescription>Risk is 0 to 1.</CardDescription>
              </CardHeader>
              <CardContent>
                <dl className="divide-y">
                  <Row label="Allow up to" value={p.safe_max.toFixed(2)} />
                  <Row label="Flag up to" value={p.suspicious_max.toFixed(2)} />
                  <Row label="Block above" value={p.suspicious_max.toFixed(2)} />
                  <Row label="Text or metadata match forces block at" value={p.content_match_override.toFixed(2)} />
                  <Row label="Pixel evidence forces block at" value={p.statistical_override.toFixed(2)} />
                </dl>
              </CardContent>
            </Card>
            <Card>
              <CardHeader>
                <CardTitle>Limits</CardTitle>
                <CardDescription>Enforced before any detector runs.</CardDescription>
              </CardHeader>
              <CardContent>
                <dl className="divide-y">
                  <Row label="Largest upload" value={formatBytes(p.max_upload_bytes)} />
                  <Row label="Largest image" value={`${(p.max_image_pixels / 1e6).toFixed(0)} MP`} />
                  <Row label="Detector timeout" value={`${p.detector_timeout_seconds} s`} />
                  <Row label="Result cache" value={p.result_cache_enabled ? 'On' : 'Off'} />
                </dl>
              </CardContent>
            </Card>
          </div>
        </>
      )}
    </div>
  )
}
