import { Link } from 'react-router-dom'
import { ArrowRight, Layers, MessageSquare, ScanText, ShieldCheck, Upload } from 'lucide-react'
import type { ComponentType, SVGProps } from 'react'
import { useEvaluation } from '@/api/hooks'
import { authEnabled, UserMenu } from '@/components/auth'
import { TurnView, type Turn } from '@/components/chat/turn'
import { CountUp } from '@/components/count-up'
import { LogoMark, Wordmark } from '@/components/logo'
import { Reveal } from '@/components/reveal'
import { ThemeToggle } from '@/components/theme-toggle'
import { Button } from '@/components/ui/button'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { MODULE_LIST } from '@/moduleInfo'
import { cn } from '@/lib/utils'

type Icon = ComponentType<SVGProps<SVGSVGElement>>

const lift =
  'transition-[transform,box-shadow] duration-200 ease-out hover:-translate-y-0.5 hover:shadow-[0_6px_16px_-8px_oklch(0_0_0/0.25)]'

/** An illustration drawn with the real chat components; its frame says it is an example. */
const EXAMPLE: Turn = {
  id: 'example',
  prompt: 'Please summarise this invoice for me.',
  files: [{ name: 'invoice.png', size: 184_320 }],
  response: {
    id: 'example',
    status: 'blocked',
    message: '',
    flagged_inputs: ['invoice.png'],
    checked: ['invoice.png'],
    reply: null,
  },
}

const STEPS: { icon: Icon; title: string; body: string }[] = [
  { icon: Upload, title: 'You send', body: 'A prompt, with up to four images, PDFs or text files.' },
  {
    icon: ScanText,
    title: 'Files are read',
    body: 'Visible and faint text, metadata, bytes in the pixel bits and hidden PDF layers are pulled out.',
  },
  {
    icon: Layers,
    title: 'Text is judged',
    body: 'Rules, a trained classifier and a language model look at the prompt and everything recovered.',
  },
  {
    icon: ShieldCheck,
    title: 'You get a verdict',
    body: 'Clean input goes on to the assistant. Malicious input is refused and shown to the administrator.',
  },
]

/** Real numbers from the server's evaluation report, or nothing if there is none. */
function Figures() {
  const { data: report } = useEvaluation()
  const pipe = report?.summary?.pipeline_flag_or_block
  const images = report?.dataset?.images_scanned
  if (!pipe || images == null) return null
  const stats = [
    { value: images, suffix: '', label: 'images scanned in our evaluation' },
    { value: pipe.tpr * 100, suffix: '%', label: 'of images with embedded content flagged or blocked' },
    { value: pipe.fpr * 100, suffix: '%', label: 'of clean images wrongly flagged' },
  ]
  return (
    <section className="space-y-5">
      <h2 className="text-xl font-semibold tracking-tight">What the image checks scored</h2>
      <dl className="grid gap-px overflow-hidden rounded-xl border bg-border sm:grid-cols-3">
        {stats.map((s) => (
          <div key={s.label} className="flex flex-col-reverse justify-end bg-card px-5 py-5">
            <dt className="text-sm text-muted-foreground">{s.label}</dt>
            <dd className="text-3xl font-semibold tracking-tight">
              <CountUp value={s.value} decimals={0} suffix={s.suffix} />
            </dd>
          </div>
        ))}
      </dl>
      <p className="max-w-[70ch] text-sm text-muted-foreground">
        No filter catches everything. Encrypted payloads and very sparse pixel embedding are not detected.
      </p>
    </section>
  )
}

export default function HomePage() {
  return (
    <div className="min-h-svh overflow-x-clip bg-background">
      <header className="sticky top-0 z-20 border-b bg-background/95">
        <div className="mx-auto flex h-14 max-w-[1100px] items-center justify-between gap-2 px-4 md:px-6">
          <Wordmark />
          <nav className="flex items-center gap-1.5">
            <Button variant="ghost" size="sm" asChild className="hidden sm:inline-flex">
              <a href="#checks">What is checked</a>
            </Button>
            <Button variant="ghost" size="sm" asChild className="hidden sm:inline-flex">
              <Link to="/dashboard">Admin console</Link>
            </Button>
            <Button variant="outline" size="sm" asChild>
              <Link to="/hidden">Find hidden data</Link>
            </Button>
            <Button size="sm" asChild>
              <Link to="/chat">Open chat</Link>
            </Button>
            <ThemeToggle />
            <UserMenu />
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-[1100px] space-y-14 px-4 pb-14 md:px-6">
        <section className="grid items-center gap-10 pt-10 lg:grid-cols-[0.95fr_1.05fr] lg:pt-14">
          <div className="space-y-6 animate-in slide-in-from-bottom-2 duration-500 motion-reduce:animate-none">
            <h1 className="text-4xl font-semibold tracking-tight text-balance md:text-5xl">
              A chat that checks every file for hidden instructions
            </h1>
            <p className="max-w-[55ch] text-base text-muted-foreground">
              Pictures and documents can carry orders meant for the AI, not for you. Aegis reads them first and refuses
              the ones that try.
            </p>
            <div className="flex flex-wrap gap-3">
              <Button size="lg" asChild>
                <Link to="/chat">
                  <MessageSquare /> Start chatting
                </Link>
              </Button>
              <Button size="lg" variant="outline" asChild>
                <Link to="/hidden">
                  <ScanText /> Find hidden data
                </Link>
              </Button>
              <a href="#how" className="self-center px-1 text-sm text-muted-foreground underline underline-offset-4 hover:text-foreground">
                See how it works
              </a>
            </div>
            {authEnabled ? <p className="text-sm text-muted-foreground">You will be asked to sign in first.</p> : null}
          </div>
          <div className="overflow-hidden rounded-xl border bg-card animate-in slide-in-from-bottom-4 duration-700 motion-reduce:animate-none">
            <p className="border-b px-4 py-3 text-sm font-medium md:px-6">Example conversation</p>
            <div className="p-4 md:p-6">
              <TurnView turn={EXAMPLE} />
            </div>
          </div>
        </section>

        <section id="how" className="scroll-mt-20 space-y-4">
          <h2 className="text-xl font-semibold tracking-tight">What happens to a message</h2>
          <ol className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {STEPS.map((step, i) => (
              <li key={step.title}>
                <Reveal delay={i * 70} className="h-full">
                  <div className={cn('h-full rounded-xl border bg-card p-5', lift)}>
                    <span className="grid size-9 place-items-center rounded-md border bg-muted">
                      <step.icon className="size-4" aria-hidden />
                    </span>
                    <h3 className="mt-4 text-base font-medium">
                      <span className="mr-2 font-mono text-sm text-muted-foreground">{i + 1}</span>
                      {step.title}
                    </h3>
                    <p className="mt-1.5 text-sm text-muted-foreground">{step.body}</p>
                  </div>
                </Reveal>
              </li>
            ))}
          </ol>
        </section>

        <section id="checks" className="scroll-mt-20 space-y-4">
          <h2 className="text-xl font-semibold tracking-tight">What is checked in a file</h2>
          <div className="overflow-hidden rounded-xl border bg-card">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Detector</TableHead>
                  <TableHead>Reads</TableHead>
                  <TableHead className="hidden md:table-cell">Cannot see</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {MODULE_LIST.map((m) => (
                  <TableRow key={m.id}>
                    <TableCell className="font-medium whitespace-normal">{m.name}</TableCell>
                    <TableCell className="whitespace-normal">{m.reads}</TableCell>
                    <TableCell className="hidden whitespace-normal text-muted-foreground md:table-cell">
                      {m.blindSpot}
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
        </section>

        <Figures />

        <section className="flex flex-col items-start justify-between gap-5 rounded-xl border bg-card p-6 md:flex-row md:items-center md:p-8">
          <div className="space-y-1.5">
            <h2 className="text-xl font-semibold tracking-tight">Send it a file you do not trust</h2>
            <p className="max-w-[55ch] text-sm text-muted-foreground">Attach an image or a document and ask your question.</p>
          </div>
          <Button size="lg" asChild>
            <Link to="/chat">
              Open chat <ArrowRight />
            </Link>
          </Button>
        </section>
      </main>

      <footer className="border-t">
        <div className="mx-auto flex max-w-[1100px] flex-wrap items-center justify-between gap-3 px-4 py-6 text-sm text-muted-foreground md:px-6">
          <span className="inline-flex items-center gap-2">
            <LogoMark className="size-4" /> Aegis, a gateway against hidden prompt injection
          </span>
          <nav className="flex gap-4">
            <Link to="/chat" className="hover:text-foreground">
              Chat
            </Link>
            <Link to="/dashboard" className="hover:text-foreground">
              Admin console
            </Link>
          </nav>
        </div>
      </footer>
    </div>
  )
}
