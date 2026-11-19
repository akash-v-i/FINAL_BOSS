import { useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { Download, History as HistoryIcon, Loader2, Search, ShieldCheck, ShieldAlert, Trash2 } from 'lucide-react'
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
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Card } from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import { Skeleton } from '@/components/ui/skeleton'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group'
import { DecisionBadge, JobStatusBadge, ScoreValue } from '@/components/risk'
import { ImageThumb } from '@/components/image-thumb'
import { EmptyState, PageHeader } from '@/components/page-header'
import { ledgerCsvUrl } from '@/api/client'
import { useAnalysesList, useDeleteAnalysis, useLedgerVerification } from '@/api/hooks'
import { formatBytes, formatDateTime, shortId } from '@/lib/format'

type Filter = 'all' | 'allow' | 'flag' | 'block'

export default function HistoryPage() {
  const { data, isPending, isError } = useAnalysesList()
  const remove = useDeleteAnalysis()
  const verify = useLedgerVerification()
  const [query, setQuery] = useState('')
  const [filter, setFilter] = useState<Filter>('all')

  const jobs = useMemo(() => data?.jobs ?? [], [data])
  const rows = useMemo(
    () =>
      jobs.filter((job) => {
        if (filter !== 'all' && job.result?.risk.decision !== filter) return false
        const q = query.trim().toLowerCase()
        return !q || job.source_name.toLowerCase().includes(q) || job.id.startsWith(q)
      }),
    [jobs, filter, query],
  )

  return (
    <div className="space-y-6">
      <PageHeader
        title="History"
        description="Every scan the gateway has made, newest first. Each row is also an entry in the hash-chained ledger."
        actions={
          <>
            <Button variant="outline" size="sm" disabled={verify.isPending} onClick={() => verify.mutate()}>
              {verify.isPending ? <Loader2 className="animate-spin" /> : <ShieldCheck />} Verify ledger
            </Button>
          <Button variant="outline" size="sm" asChild>
            <a href={ledgerCsvUrl()} download="aegis-ledger.csv">
              <Download /> Ledger CSV
            </a>
          </Button>
          </>
        }
      />

      {verify.data ? (
        <Alert variant={verify.data.valid ? 'default' : 'destructive'}>
          {verify.data.valid ? <ShieldCheck /> : <ShieldAlert />}
          <AlertTitle>{verify.data.valid ? 'The ledger is intact' : 'The ledger has been altered'}</AlertTitle>
          <AlertDescription>
            {verify.data.valid
              ? `${verify.data.entries} entries re-checked, each one covering the one before it. Latest hash ${verify.data.head_hash?.slice(0, 16) ?? 'none'}.`
              : `${verify.data.reason}, at entry ${verify.data.broken_at_seq}.`}
          </AlertDescription>
        </Alert>
      ) : null}

      <div className="flex flex-wrap items-center gap-3">
        <div className="relative w-full sm:w-72">
          <Search className="pointer-events-none absolute left-2.5 top-1/2 size-4 -translate-y-1/2 text-muted-foreground" aria-hidden />
          <Input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search by name or ID"
            aria-label="Search scans"
            className="pl-8"
          />
        </div>
        <ToggleGroup
          type="single"
          variant="outline"
          size="sm"
          value={filter}
          onValueChange={(v) => setFilter((v || 'all') as Filter)}
          aria-label="Filter by decision"
        >
          <ToggleGroupItem value="all">All</ToggleGroupItem>
          <ToggleGroupItem value="allow">Allowed</ToggleGroupItem>
          <ToggleGroupItem value="flag">Flagged</ToggleGroupItem>
          <ToggleGroupItem value="block">Blocked</ToggleGroupItem>
        </ToggleGroup>
      </div>

      <Card className="overflow-hidden p-0">
        {isPending ? (
          <div className="space-y-2 p-4">
            {[0, 1, 2, 3].map((i) => (
              <Skeleton key={i} className="h-12 w-full" />
            ))}
          </div>
        ) : isError ? (
          <EmptyState title="History could not be loaded">The API did not answer.</EmptyState>
        ) : rows.length === 0 ? (
          <EmptyState
            icon={<HistoryIcon />}
            title={jobs.length === 0 ? 'No scans yet' : 'No scans match'}
            action={
              jobs.length === 0 ? (
                <Button variant="outline" size="sm" asChild>
                  <Link to="/dashboard">Scan an image</Link>
                </Button>
              ) : undefined
            }
          >
            {jobs.length === 0 ? 'Scans appear here once you upload an image.' : 'Change the search or the filter.'}
          </EmptyState>
        ) : (
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead className="w-14">
                  <span className="sr-only">Preview</span>
                </TableHead>
                <TableHead>Image</TableHead>
                <TableHead>Decision</TableHead>
                <TableHead className="text-right">Risk</TableHead>
                <TableHead className="hidden md:table-cell">Scanned</TableHead>
                <TableHead className="w-12">
                  <span className="sr-only">Actions</span>
                </TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {rows.map((job) => (
                <TableRow key={job.id}>
                  <TableCell>
                    <ImageThumb jobId={job.id} alt="" />
                  </TableCell>
                  <TableCell className="max-w-0 min-w-40">
                    <Link
                      to={`/dashboard/results/${job.id}`}
                      className="block truncate font-medium underline-offset-4 hover:underline"
                    >
                      {job.source_name}
                    </Link>
                    <span className="block text-xs text-muted-foreground">
                      {shortId(job.id)}, {formatBytes(job.size_bytes)}
                      {job.parent_job_id ? ', sanitized copy' : ''}
                    </span>
                  </TableCell>
                  <TableCell>
                    {job.result ? <DecisionBadge decision={job.result.risk.decision} /> : <JobStatusBadge job={job} />}
                  </TableCell>
                  <TableCell className="text-right">
                    <ScoreValue score={job.result?.risk.risk_score} />
                  </TableCell>
                  <TableCell className="hidden text-muted-foreground md:table-cell">
                    {formatDateTime(job.created_at)}
                  </TableCell>
                  <TableCell>
                    <AlertDialog>
                      <AlertDialogTrigger asChild>
                        <Button variant="ghost" size="icon-sm" aria-label={`Delete ${job.source_name}`}>
                          <Trash2 />
                        </Button>
                      </AlertDialogTrigger>
                      <AlertDialogContent>
                        <AlertDialogHeader>
                          <AlertDialogTitle>Delete this scan?</AlertDialogTitle>
                          <AlertDialogDescription>
                            {job.source_name} and its report are removed. This cannot be undone.
                          </AlertDialogDescription>
                        </AlertDialogHeader>
                        <AlertDialogFooter>
                          <AlertDialogCancel>Keep it</AlertDialogCancel>
                          <AlertDialogAction
                            onClick={() =>
                              remove.mutate(job.id, {
                                onSuccess: () => toast.success('Scan deleted'),
                                onError: (e) => toast.error('Could not delete', { description: e.message }),
                              })
                            }
                          >
                            Delete
                          </AlertDialogAction>
                        </AlertDialogFooter>
                      </AlertDialogContent>
                    </AlertDialog>
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
      </Card>
    </div>
  )
}
