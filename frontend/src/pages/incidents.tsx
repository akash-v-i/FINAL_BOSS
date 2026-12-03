import { useState } from 'react'
import { Link } from 'react-router-dom'
import { FileText, MessageSquareWarning } from 'lucide-react'
import { imageUrl } from '@/api/client'
import { useIncidents } from '@/api/hooks'
import { CopyButton } from '@/components/copy-button'
import { ImageThumb } from '@/components/image-thumb'
import { EmptyState, PageHeader } from '@/components/page-header'
import { DecisionBadge, ScoreValue } from '@/components/risk'
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader } from '@/components/ui/card'
import { Skeleton } from '@/components/ui/skeleton'
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group'
import { formatDateTime, formatRelative } from '@/lib/format'
import type { ChatAttachment, ChatIncident } from '@/types'

function AttachmentRow({ file }: { file: ChatAttachment }) {
  return (
    <li className="flex flex-col gap-3 rounded-lg border p-3 sm:flex-row">
      {file.job_id && file.kind === 'image' ? (
        <a href={imageUrl(file.job_id)} target="_blank" rel="noreferrer" className="self-start rounded-md">
          <ImageThumb jobId={file.job_id} alt={`Attached image ${file.name}`} size="lg" className="object-contain" />
        </a>
      ) : (
        <span className="grid size-28 shrink-0 place-items-center rounded-md border bg-muted">
          <FileText className="size-5 text-muted-foreground" aria-hidden />
        </span>
      )}
      <div className="min-w-0 flex-1 space-y-2">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-sm font-medium break-all">{file.name}</span>
          <DecisionBadge decision={file.decision} />
          <ScoreValue score={file.score} />
          {file.job_id ? (
            <Button variant="link" size="sm" className="ml-auto h-auto p-0" asChild>
              <Link to={`/dashboard/results/${file.job_id}`}>Full evidence</Link>
            </Button>
          ) : null}
        </div>
        {file.text ? (
          <>
            <p className="text-xs text-muted-foreground">Text recovered from the file</p>
            <pre className="max-h-32 overflow-auto rounded-md bg-muted p-2 font-mono text-xs whitespace-pre-wrap wrap-break-word">
              {file.text}
            </pre>
          </>
        ) : (
          <p className="text-xs text-muted-foreground">No text was recovered from this file.</p>
        )}
      </div>
    </li>
  )
}

function Incident({ incident }: { incident: ChatIncident }) {
  return (
    <Card>
      <CardHeader className="flex flex-wrap items-center gap-3">
        <DecisionBadge decision={incident.status === 'blocked' ? 'block' : 'flag'} />
        <span className="inline-flex min-w-0 items-center gap-1 font-mono text-xs break-all">
          {incident.user_id}
          <CopyButton value={incident.user_id} label="user ID" />
        </span>
        <time
          className="ml-auto text-xs text-muted-foreground"
          dateTime={incident.created_at}
          title={formatDateTime(incident.created_at)}
        >
          {formatRelative(incident.created_at)}
        </time>
      </CardHeader>
      <CardContent className="space-y-4">
        <div className="space-y-1.5">
          <h2 className="text-sm font-medium">Prompt</h2>
          <p className="max-h-40 overflow-auto rounded-md border bg-muted p-3 text-sm whitespace-pre-wrap wrap-break-word">
            {incident.prompt || 'No text was typed; only files were sent.'}
          </p>
        </div>
        {incident.attachments.length ? (
          <div className="space-y-1.5">
            <h2 className="text-sm font-medium">Files</h2>
            <ul className="space-y-2">
              {incident.attachments.map((file, i) => (
                <AttachmentRow key={file.job_id ?? i} file={file} />
              ))}
            </ul>
          </div>
        ) : null}
        <div className="space-y-1.5">
          <h2 className="text-sm font-medium">Why it was stopped</h2>
          <ul className="list-disc space-y-1 pl-5 text-sm text-muted-foreground">
            {incident.reasons.map((reason) => (
              <li key={reason}>{reason}</li>
            ))}
          </ul>
        </div>
      </CardContent>
    </Card>
  )
}

type Filter = 'all' | 'blocked' | 'warning'

export default function IncidentsPage() {
  const { data, isPending, isError, error } = useIncidents()
  const [filter, setFilter] = useState<Filter>('all')
  const shown = (data ?? []).filter((i) => filter === 'all' || i.status === filter)

  return (
    <div className="space-y-6">
      <PageHeader
        title="Blocked messages"
        description="Prompts and files from the chat that were refused or marked suspicious, newest first. Clean messages are not stored."
        actions={
          <ToggleGroup
            type="single"
            variant="outline"
            size="sm"
            value={filter}
            onValueChange={(v) => v && setFilter(v as Filter)}
            aria-label="Filter messages"
          >
            <ToggleGroupItem value="all">All</ToggleGroupItem>
            <ToggleGroupItem value="blocked">Blocked</ToggleGroupItem>
            <ToggleGroupItem value="warning">Suspicious</ToggleGroupItem>
          </ToggleGroup>
        }
      />
      {isPending ? (
        <div className="space-y-4">
          <Skeleton className="h-40 w-full" />
          <Skeleton className="h-40 w-full" />
        </div>
      ) : isError ? (
        <Alert variant="destructive">
          <AlertTitle>Could not load the messages</AlertTitle>
          <AlertDescription>{error.message}</AlertDescription>
        </Alert>
      ) : shown.length === 0 ? (
        <Card>
          <EmptyState icon={<MessageSquareWarning />} title="Nothing here">
            No chat message matching this filter has been stopped.
          </EmptyState>
        </Card>
      ) : (
        <div className="space-y-4">
          {shown.map((incident) => (
            <Incident key={incident.id} incident={incident} />
          ))}
        </div>
      )}
    </div>
  )
}
