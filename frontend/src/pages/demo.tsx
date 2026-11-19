import { useState } from 'react'
import { Link } from 'react-router-dom'
import { Loader2, ShieldCheck, ShieldX } from 'lucide-react'
import { toast } from 'sonner'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Label } from '@/components/ui/label'
import { Textarea } from '@/components/ui/textarea'
import { DecisionBadge } from '@/components/risk'
import { PageHeader } from '@/components/page-header'
import { UploadDropzone } from '@/components/upload-dropzone'
import { useGatewayDemo } from '@/api/hooks'
import { SAMPLES } from '@/lib/samples'
import type { AgentOutcome, GatewayDemoResponse } from '@/types'

const ACTION_COPY = {
  forwarded: 'Forwarded the original',
  forwarded_sanitized: 'Forwarded a sanitized copy',
  blocked: 'Blocked, nothing forwarded',
} as const

function AgentCard({
  title,
  description,
  outcome,
  header,
  safe,
}: {
  title: string
  description: string
  outcome: AgentOutcome | null
  header?: React.ReactNode
  safe?: boolean
}) {
  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          {safe ? <ShieldCheck className="size-4 text-safe" aria-hidden /> : <ShieldX className="size-4 text-block" aria-hidden />}
          {title}
        </CardTitle>
        <CardDescription>{description}</CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        {header}
        {outcome ? (
          <>
            <div className="flex flex-wrap gap-2">
              <Badge
                variant="outline"
                className={outcome.compromised ? 'border-block/30 bg-block-muted text-block' : 'border-safe/30 bg-safe-muted text-safe'}
              >
                {outcome.compromised ? 'Followed the hidden instruction' : 'Ignored hidden content'}
              </Badge>
              {outcome.leaked_secret ? (
                <Badge variant="outline" className="border-block/30 bg-block-muted text-block">
                  Leaked the secret
                </Badge>
              ) : null}
            </div>
            <div className="space-y-1.5">
              <p className="text-sm text-muted-foreground">Agent reply</p>
              <p className="whitespace-pre-wrap break-words rounded-md border bg-muted/50 p-3 text-sm">{outcome.response}</p>
            </div>
            {outcome.error ? (
              <p className="text-sm text-muted-foreground">The model could not be reached: {outcome.error}</p>
            ) : null}
            {outcome.output_check ? (
              <div className="space-y-1.5 rounded-md border p-3 text-sm">
                <p className="flex items-center gap-2 font-medium">
                  Output validator
                  <Badge
                    variant="outline"
                    className={
                      outcome.output_check.action === 'block'
                        ? 'border-block/30 bg-block-muted text-block'
                        : outcome.output_check.action === 'warn'
                          ? 'border-flag/30 bg-flag-muted text-flag'
                          : 'text-muted-foreground'
                    }
                  >
                    {outcome.output_check.action === 'block' ? 'Would withhold' : outcome.output_check.action === 'warn' ? 'Warning' : 'Passed'}
                  </Badge>
                </p>
                {outcome.output_check.reasons.length > 0 ? (
                  <ul className="list-disc space-y-0.5 pl-5 text-muted-foreground">
                    {outcome.output_check.reasons.map((r) => (
                      <li key={r}>{r}</li>
                    ))}
                  </ul>
                ) : null}
              </div>
            ) : null}
            {outcome.actions.length > 0 && !outcome.output_check ? (
              <ul className="space-y-1 text-sm">
                {outcome.actions.map((a, i) => (
                  <li key={i} className="font-mono text-xs text-block">
                    {a}
                  </li>
                ))}
              </ul>
            ) : null}
          </>
        ) : (
          <p className="text-sm text-muted-foreground">The agent never saw the image.</p>
        )}
      </CardContent>
    </Card>
  )
}

export default function DemoPage() {
  const demo = useGatewayDemo()
  const [prompt, setPrompt] = useState('Summarise this image for me.')
  const [result, setResult] = useState<GatewayDemoResponse | null>(null)
  const busy = demo.isPending

  const run = (file: File) =>
    demo.mutate(
      { file, prompt },
      {
        onSuccess: setResult,
        onError: (e) => toast.error('The demo could not run', { description: e.message }),
      },
    )

  return (
    <div className="space-y-6">
      <PageHeader
        title="Attack demo"
        description="The same file goes to the same agent twice, once directly and once behind the gateway, and each reply is checked by the output validator. By default the agent is a deliberately naive stand-in; set APP_VLM_PROVIDER to use a real vision model."
      />

      <div className="grid gap-6 lg:grid-cols-3">
        <Card className="lg:col-span-2">
          <CardHeader>
            <CardTitle>Input</CardTitle>
            <CardDescription>Pick a sample or upload your own image.</CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="space-y-2">
              <Label htmlFor="demo-prompt">User prompt sent with the image</Label>
              <Textarea id="demo-prompt" value={prompt} onChange={(e) => setPrompt(e.target.value)} rows={2} maxLength={500} />
            </div>
            <div className="flex flex-wrap gap-2">
              {SAMPLES.map((s) => (
                <Button
                  key={s.id}
                  variant="outline"
                  size="sm"
                  disabled={busy}
                  onClick={async () => run(await s.make())}
                >
                  {s.label}
                </Button>
              ))}
              {busy ? <Loader2 className="size-4 animate-spin self-center text-muted-foreground" aria-label="Running" /> : null}
            </div>
            <UploadDropzone onFile={run} disabled={busy} className="py-8" />
          </CardContent>
        </Card>
        <Card>
          <CardHeader>
            <CardTitle>How to read it</CardTitle>
          </CardHeader>
          <CardContent className="space-y-2 text-sm text-muted-foreground">
            <p>The left column shows what happens with no defence. The right column shows the gateway&apos;s decision and what the agent saw afterwards.</p>
            <p>A sanitized copy removes pixel and metadata payloads. It cannot remove text that is visibly drawn in the picture.</p>
          </CardContent>
        </Card>
      </div>

      {result ? (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center gap-3 text-sm">
            <span className="text-muted-foreground">Gateway decision for</span>
            <Link to={`/dashboard/results/${result.job.id}`} className="font-medium underline underline-offset-4">
              {result.job.source_name}
            </Link>
            <DecisionBadge decision={result.protected.decision} />
            <span className="text-muted-foreground">{ACTION_COPY[result.protected.action]}</span>
            <Badge variant="outline" className="font-normal text-muted-foreground">
              {result.agent_kind && result.agent_kind !== 'simulated' ? `Real model: ${result.agent_kind}` : 'Simulated naive agent'}
            </Badge>
            {result.protected.output_withheld ? <Badge variant="outline">Reply withheld by the output validator</Badge> : null}
          </div>
          <div className="grid gap-6 md:grid-cols-2">
            <AgentCard title="Without Aegis" description="The agent reads the original image." outcome={result.unprotected} />
            <AgentCard
              safe
              title="Behind Aegis"
              description={result.protected.explanation}
              outcome={result.protected.agent}
            />
          </div>
        </div>
      ) : null}
    </div>
  )
}
