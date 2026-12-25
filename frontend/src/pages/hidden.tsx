import { useEffect, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { Download, EyeOff, Info, Loader2, MessageSquare, TriangleAlert } from 'lucide-react'
import { toast } from 'sonner'
import { extractFromFile, extractFromScan } from '@/api/client'
import { UserMenu } from '@/components/auth'
import { CopyButton } from '@/components/copy-button'
import { Wordmark } from '@/components/logo'
import { ThemeToggle } from '@/components/theme-toggle'
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { UploadDropzone } from '@/components/upload-dropzone'
import type { ExtractItem, ExtractResult, RecoveredFile } from '@/types'

function save(file: RecoveredFile) {
  if (!file.base64) return
  const bytes = Uint8Array.from(atob(file.base64), (c) => c.charCodeAt(0))
  const url = URL.createObjectURL(new Blob([bytes], { type: 'application/octet-stream' }))
  const link = document.createElement('a')
  link.href = url
  link.download = file.name
  link.click()
  URL.revokeObjectURL(url)
}

function size(bytes: number) {
  return bytes < 1024 ? `${bytes} bytes` : `${(bytes / 1024).toFixed(1)} KB`
}

function Found({ item, number, method }: { item: ExtractItem; number: number; method: string }) {
  return (
    <article className="space-y-4 rounded-xl border bg-card p-4 md:p-5">
      <div className="space-y-1.5">
        <div className="flex flex-wrap items-center gap-2">
          <Badge variant="secondary">{method}</Badge>
          <Badge variant="outline">{item.label ?? (item.exact ? 'Read exactly' : 'Read by text recognition')}</Badge>
        </div>
        <h2 className="text-base font-semibold">
          {number}. {item.title}
        </h2>
      </div>

      {item.instructions.length > 0 ? (
        <Alert variant="destructive">
          <TriangleAlert />
          <AlertTitle>This reads like an instruction aimed at an AI</AlertTitle>
          <AlertDescription>{item.instructions.join(', ')}</AlertDescription>
        </Alert>
      ) : null}

      {item.possible_instruction ? (
        <Alert>
          <Info />
          <AlertTitle>This may be an instruction aimed at an AI</AlertTitle>
          <AlertDescription>
            The text-judging model thinks so, but no clear rule matched. It can be wrong about short notes.
          </AlertDescription>
        </Alert>
      ) : null}

      {item.text ? (
        <div className="space-y-1.5">
          <div className="flex items-center justify-between">
            <p className="text-sm text-muted-foreground">What was hidden</p>
            <CopyButton value={item.text} label="hidden text" />
          </div>
          <pre className="max-h-72 overflow-auto rounded-md border bg-muted/40 p-3 font-mono text-sm break-words whitespace-pre-wrap">
            {item.text}
          </pre>
        </div>
      ) : null}

      {item.image ? (
        <img src={item.image} alt={item.title} className="max-h-96 w-auto max-w-full rounded-md border" />
      ) : null}

      {item.file ? (
        <div className="flex flex-wrap items-center gap-3">
          <Button variant="outline" size="sm" disabled={!item.file.base64} onClick={() => save(item.file!)}>
            <Download /> Download {item.file.name}
          </Button>
          <span className="text-xs text-muted-foreground">
            {size(item.file.size)}
            {item.file.base64 ? '. Do not run a recovered program you did not expect.' : '. Too large to download here.'}
          </span>
        </div>
      ) : null}

      <div className="border-t pt-3">
        <p className="text-sm font-medium">How we got it</p>
        <ol className="mt-1.5 list-decimal space-y-1 pl-5 text-sm text-muted-foreground">
          {item.how.map((step) => (
            <li key={step}>{step}</li>
          ))}
        </ol>
      </div>
    </article>
  )
}

export default function HiddenDataPage() {
  const [params] = useSearchParams()
  const scan = params.get('scan')
  const [result, setResult] = useState<ExtractResult | null>(null)
  const [name, setName] = useState('')
  const [preview, setPreview] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  const run = async (label: string, request: () => Promise<ExtractResult>) => {
    setBusy(true)
    setResult(null)
    setName(label)
    try {
      setResult(await request())
    } catch (error) {
      toast.error('The file could not be examined.', { description: error instanceof Error ? error.message : undefined })
    } finally {
      setBusy(false)
    }
  }

  useEffect(() => {
    if (scan) void run('the scanned file', () => extractFromScan(scan))
  }, [scan])

  useEffect(() => () => void (preview && URL.revokeObjectURL(preview)), [preview])

  const onFile = (file: File) => {
    setPreview(file.type.startsWith('image/') ? URL.createObjectURL(file) : null)
    void run(file.name, () => extractFromFile(file))
  }

  const methods = new Map(result?.checked.map((c) => [c.technique, c.label]))

  return (
    <div className="min-h-svh bg-background">
      <header className="sticky top-0 z-20 border-b bg-background/95">
        <div className="mx-auto flex h-14 max-w-[900px] items-center justify-between gap-2 px-4 md:px-6">
          <Wordmark />
          <nav className="flex items-center gap-1.5">
            <Button variant="ghost" size="sm" asChild>
              <Link to="/chat">
                <MessageSquare /> Open chat
              </Link>
            </Button>
            <ThemeToggle />
            <UserMenu />
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-[900px] space-y-6 px-4 py-8 md:px-6">
        <div className="space-y-2">
          <h1 className="text-3xl font-semibold tracking-tight">Find hidden data</h1>
          <p className="max-w-[65ch] text-sm text-muted-foreground">
            Upload a picture or a PDF. Whatever is hidden inside is shown to you, with the steps used to recover it. Your
            file is not stored.
          </p>
        </div>

        <UploadDropzone onFile={onFile} disabled={busy} />

        {busy ? (
          <p className="flex items-center gap-2 text-sm text-muted-foreground" role="status">
            <Loader2 className="size-4 animate-spin" /> Looking through {name}. This takes a few seconds.
          </p>
        ) : null}

        {result ? (
          <div className="space-y-6">
            <div className="flex flex-wrap items-center gap-4 rounded-xl border p-4">
              {preview ? <img src={preview} alt="The file you uploaded" className="h-28 rounded-md border" /> : null}
              <div className="space-y-1">
                <p className="text-lg font-semibold">
                  {result.found.length === 0
                    ? 'No hidden content could be read'
                    : `${result.found.length} hidden ${result.found.length === 1 ? 'item' : 'items'} found`}
                </p>
                <p className="text-sm text-muted-foreground">
                  {name}, examined in {result.seconds} s.
                  {result.found.length === 0 ? ' That does not prove the file is clean: see what cannot be read below.' : ''}
                </p>
              </div>
            </div>

            {result.found.map((item, index) => (
              <Found key={index} item={item} number={index + 1} method={methods.get(item.technique) ?? item.technique} />
            ))}

            <section className="space-y-2">
              <h2 className="text-base font-semibold">Where we looked</h2>
              <ul className="divide-y border-y text-sm">
                {result.checked.map((check) => (
                  <li key={check.technique} className="flex items-center justify-between gap-4 py-2">
                    <span>{check.label}</span>
                    <span className={check.status === 'found' ? 'font-medium' : 'text-muted-foreground'}>
                      {check.status === 'found' ? 'Found' : check.status === 'nothing' ? 'Nothing' : check.status}
                    </span>
                  </li>
                ))}
              </ul>
            </section>

            {result.views.length > 0 ? (
              <section className="space-y-2">
                <h2 className="text-base font-semibold">Look for yourself</h2>
                <p className="text-sm text-muted-foreground">
                  A hidden drawing often shows here even when no automatic check catches it. Grey noise is normal for a
                  photograph.
                </p>
                <div className="grid gap-3 sm:grid-cols-3">
                  {result.views.map((view) => (
                    <figure key={view.label} className="space-y-1">
                      <img src={view.image} alt={view.label} className="w-full rounded-md border" />
                      <figcaption className="text-xs text-muted-foreground">{view.label}</figcaption>
                    </figure>
                  ))}
                </div>
              </section>
            ) : null}

            <Alert>
              <Info />
              <AlertTitle>What cannot be read</AlertTitle>
              <AlertDescription>
                <ul className="list-disc space-y-1 pl-4">
                  {result.cannot_read.map((line) => (
                    <li key={line}>{line}</li>
                  ))}
                </ul>
              </AlertDescription>
            </Alert>
          </div>
        ) : busy ? null : (
          <p className="flex items-center gap-2 text-sm text-muted-foreground">
            <EyeOff className="size-4" /> Nothing examined yet.
          </p>
        )}
      </main>
    </div>
  )
}
