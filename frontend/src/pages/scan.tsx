import { useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { Link2, Loader2, ScanSearch } from 'lucide-react'
import { toast } from 'sonner'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardAction, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Skeleton } from '@/components/ui/skeleton'
import { Input } from '@/components/ui/input'
import { Textarea } from '@/components/ui/textarea'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { DetectorStateBadge, JobStatusBadge } from '@/components/risk'
import { ImageThumb } from '@/components/image-thumb'
import { EmptyState, PageHeader } from '@/components/page-header'
import { UploadDropzone } from '@/components/upload-dropzone'
import { CopyButton } from '@/components/copy-button'
import { useAnalysesList, usePolicy, useScanText, useScanUrl, useUploadAnalysis } from '@/api/hooks'
import { MODULE_INFO, MODULE_LIST } from '@/moduleInfo'
import { SAMPLES, type Sample } from '@/lib/samples'
import { formatRelative } from '@/lib/format'
import { DecisionBadge, ScoreValue } from '@/components/risk'

export default function ScanPage() {
  const navigate = useNavigate()
  const upload = useUploadAnalysis()
  const scanLink = useScanUrl()
  const scanPrompt = useScanText()
  const [link, setLink] = useState('')
  const [prompt, setPrompt] = useState('')
  const { data: list, isPending: listPending } = useAnalysesList()
  const { data: policy, isPending: policyPending } = usePolicy()
  const [preparing, setPreparing] = useState<string | null>(null)
  const busy = upload.isPending || scanLink.isPending || preparing !== null

  const submit = (file: File) =>
    upload.mutate(file, {
      onSuccess: (job) => navigate(`/dashboard/results/${job.id}`),
      onError: (error) => toast.error('The upload was rejected', { description: error.message }),
    })

  const submitLink = () =>
    scanLink.mutate(link.trim(), {
      onSuccess: (job) => navigate(`/dashboard/results/${job.id}`),
      onError: (error) => toast.error('That link could not be scanned', { description: error.message }),
    })

  const runSample = async (sample: Sample) => {
    setPreparing(sample.id)
    try {
      submit(await sample.make())
    } finally {
      setPreparing(null)
    }
  }

  const recent = (list?.jobs ?? []).slice(0, 5)

  return (
    <div className="space-y-6">
      <PageHeader
        title="Scan an image"
        description="Every file goes through the detectors before anything downstream can read it. The decision is allow, flag (a sanitized copy is forwarded) or block."
      />

      <div className="grid gap-6 lg:grid-cols-3">
        <div className="space-y-6 lg:col-span-2">
          <Card>
            <CardHeader>
              <CardTitle>Scan</CardTitle>
              <CardDescription>Upload a file, give a link, or paste text. All three go through the same checks.</CardDescription>
            </CardHeader>
            <CardContent>
              <Tabs defaultValue="file">
                <TabsList>
                  <TabsTrigger value="file">File</TabsTrigger>
                  <TabsTrigger value="link">Link</TabsTrigger>
                  <TabsTrigger value="text">Text</TabsTrigger>
                </TabsList>
                <TabsContent value="file" className="pt-4">
                  <UploadDropzone onFile={submit} disabled={busy} />
                </TabsContent>
                <TabsContent value="link" className="space-y-3 pt-4">
                  <form
                    className="flex flex-col gap-3 sm:flex-row"
                    onSubmit={(e) => {
                      e.preventDefault()
                      if (link.trim()) submitLink()
                    }}
                  >
                    <Input
                      value={link}
                      onChange={(e) => setLink(e.target.value)}
                      placeholder="https://example.com/image.png"
                      aria-label="Link to an image or PDF"
                      inputMode="url"
                    />
                    <Button type="submit" disabled={busy || !link.trim()}>
                      {scanLink.isPending ? <Loader2 className="animate-spin" /> : <Link2 />}
                      Fetch and scan
                    </Button>
                  </form>
                  <p className="text-sm text-muted-foreground">
                    Only public http and https addresses are fetched. Private, local and cloud-metadata addresses are refused.
                  </p>
                </TabsContent>
                <TabsContent value="text" className="space-y-3 pt-4">
                  <Textarea
                    value={prompt}
                    onChange={(e) => setPrompt(e.target.value)}
                    rows={5}
                    maxLength={20000}
                    placeholder="Paste a prompt or a document to check it for injected instructions"
                    aria-label="Text to scan"
                  />
                  <Button disabled={!prompt.trim() || scanPrompt.isPending} onClick={() => scanPrompt.mutate(prompt)}>
                    {scanPrompt.isPending ? <Loader2 className="animate-spin" /> : <ScanSearch />}
                    Scan text
                  </Button>
                  {scanPrompt.data ? (
                    <div className="space-y-3 rounded-md border p-4">
                      <div className="flex flex-wrap items-center gap-3">
                        <DecisionBadge decision={scanPrompt.data.decision} />
                        <span className="text-sm text-muted-foreground">
                          Score <ScoreValue score={scanPrompt.data.score} className="text-foreground" />
                        </span>
                        {scanPrompt.data.classifier_probability != null ? (
                          <span className="text-sm text-muted-foreground">
                            Classifier <ScoreValue score={scanPrompt.data.classifier_probability} className="text-foreground" />
                          </span>
                        ) : null}
                      </div>
                      {scanPrompt.data.hits.length > 0 ? (
                        <ul className="divide-y border-y text-sm">
                          {scanPrompt.data.hits.map((hit, i) => (
                            <li key={i} className="space-y-1 py-2">
                              <p className="font-medium">{hit.title}</p>
                              <p className="break-words font-mono text-xs text-muted-foreground">{hit.matched_text}</p>
                            </li>
                          ))}
                        </ul>
                      ) : (
                        <p className="text-sm text-muted-foreground">No injected instructions found.</p>
                      )}
                      {scanPrompt.data.sanitized_text ? (
                        <div className="space-y-1.5">
                          <p className="flex items-center justify-between gap-2 text-sm text-muted-foreground">
                            <span>
                              Sanitized text, {scanPrompt.data.removed?.length ?? 0} instruction-like sentence(s) removed
                              {scanPrompt.data.score_after != null ? `, rescanned at ${scanPrompt.data.score_after.toFixed(2)}` : ''}
                            </span>
                            <CopyButton value={scanPrompt.data.sanitized_text} label="sanitized text" />
                          </p>
                          <pre className="max-h-48 overflow-auto whitespace-pre-wrap break-words rounded-md border bg-muted/50 p-3 font-mono text-xs">
                            {scanPrompt.data.sanitized_text}
                          </pre>
                        </div>
                      ) : null}
                    </div>
                  ) : null}
                </TabsContent>
              </Tabs>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Try a sample</CardTitle>
              <CardDescription>
                Synthetic images generated in your browser, then scanned for real by the API.
              </CardDescription>
            </CardHeader>
            <CardContent className="divide-y">
              {SAMPLES.map((sample) => (
                <div key={sample.id} className="flex flex-wrap items-center justify-between gap-3 py-3 first:pt-0 last:pb-0">
                  <div className="min-w-0 space-y-0.5">
                    <p className="flex flex-wrap items-center gap-2 text-sm font-medium">
                      {sample.label}
                      <Badge variant="outline" className="font-normal text-muted-foreground">
                        Expected: {sample.expected === 'allow' ? 'allowed' : 'blocked'}
                      </Badge>
                    </p>
                    <p className="text-sm text-muted-foreground">{sample.description}</p>
                  </div>
                  <Button variant="outline" size="sm" disabled={busy} onClick={() => runSample(sample)}>
                    {preparing === sample.id || (upload.isPending && preparing === null) ? (
                      <Loader2 className="animate-spin" />
                    ) : null}
                    Scan this sample
                  </Button>
                </div>
              ))}
            </CardContent>
          </Card>
        </div>

        <div className="space-y-6">
          <Card>
            <CardHeader>
              <CardTitle>Detectors</CardTitle>
              <CardDescription>What will actually run on the next scan.</CardDescription>
              <CardAction>
                <Button variant="ghost" size="xs" asChild>
                  <Link to="/dashboard/policy">Policy</Link>
                </Button>
              </CardAction>
            </CardHeader>
            <CardContent>
              {policyPending ? (
                <div className="space-y-3">
                  {MODULE_LIST.map((m) => (
                    <Skeleton key={m.id} className="h-5 w-full" />
                  ))}
                </div>
              ) : !policy ? (
                <p className="text-sm text-muted-foreground">Status unavailable until the API answers.</p>
              ) : (
                <ul className="space-y-2.5">
                  {MODULE_LIST.map((module) => {
                    const status = policy.detectors.find((d) => d.name === module.id)
                    const state = !status?.available ? 'unavailable' : status.advisory ? 'advisory' : 'active'
                    return (
                      <li key={module.id} className="flex items-center justify-between gap-3 text-sm">
                        <Link
                          to={`/dashboard/modules/${module.id}`}
                          className="underline-offset-4 hover:underline"
                        >
                          {MODULE_INFO[module.id].short}
                        </Link>
                        <DetectorStateBadge state={state} />
                      </li>
                    )
                  })}
                </ul>
              )}
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Recent scans</CardTitle>
              <CardAction>
                <Button variant="ghost" size="xs" asChild>
                  <Link to="/dashboard/history">All scans</Link>
                </Button>
              </CardAction>
            </CardHeader>
            <CardContent>
              {listPending ? (
                <div className="space-y-3">
                  {[0, 1, 2].map((i) => (
                    <Skeleton key={i} className="h-9 w-full" />
                  ))}
                </div>
              ) : recent.length === 0 ? (
                <EmptyState title="No scans yet" className="py-6">
                  Scan a sample or upload an image and it will appear here.
                </EmptyState>
              ) : (
                <ul className="-mx-2 space-y-0.5">
                  {recent.map((job) => (
                    <li key={job.id}>
                      <Link
                        to={`/dashboard/results/${job.id}`}
                        className="flex items-center gap-3 rounded-md px-2 py-1.5 hover:bg-muted"
                      >
                        <ImageThumb jobId={job.id} alt="" />
                        <span className="min-w-0 flex-1">
                          <span className="block truncate text-sm">{job.source_name}</span>
                          <span className="block text-xs text-muted-foreground">{formatRelative(job.created_at)}</span>
                        </span>
                        {job.result ? <DecisionBadge decision={job.result.risk.decision} /> : <JobStatusBadge job={job} />}
                      </Link>
                    </li>
                  ))}
                </ul>
              )}
            </CardContent>
          </Card>
        </div>
      </div>
    </div>
  )
}
