import { lazy, Suspense, useState, type ReactNode } from 'react'
import {
  Check,
  CircleCheck,
  CircleStop,
  Copy,
  FileText,
  ImageIcon,
  OctagonX,
  Pencil,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  TriangleAlert,
  WifiOff,
} from 'lucide-react'
import { Attachment, AttachmentContent, AttachmentDescription, AttachmentMedia, AttachmentTitle } from '@/components/ui/attachment'
import { Bubble, BubbleContent } from '@/components/ui/bubble'
import { Button } from '@/components/ui/button'
import { ChainOfThought, ChainOfThoughtContent, ChainOfThoughtItem, ChainOfThoughtStep, ChainOfThoughtTrigger } from '@/components/ui/chain-of-thought'
import { Dialog, DialogContent, DialogTitle, DialogTrigger } from '@/components/ui/dialog'
import { Loader } from '@/components/ui/loader'
import { Message, MessageContent } from '@/components/ui/message'
import { ResponseStream } from '@/components/ui/response-stream'
import { SystemMessage } from '@/components/ui/system-message'
import { TextShimmer } from '@/components/ui/text-shimmer'
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'
import { LogoMark } from '@/components/logo'
import type { Turn, TurnFile } from '@/lib/chat-store'
import { formatBytes } from '@/lib/format'
import { cn } from '@/lib/utils'
import type { ChatResponse } from '@/types'

export type { Turn, TurnFile }

// Markdown and syntax highlighting are large, so they load with the first reply.
const Markdown = lazy(() => import('@/components/ui/markdown').then((m) => ({ default: m.Markdown })))

const PROSE =
  'space-y-3 leading-relaxed [&_a]:underline [&_a]:underline-offset-4 [&_h1]:text-lg [&_h1]:font-semibold [&_h2]:text-base [&_h2]:font-semibold [&_ol]:list-decimal [&_ol]:space-y-1 [&_ol]:pl-5 [&_table]:w-full [&_td]:border-t [&_td]:py-1.5 [&_td]:pr-3 [&_th]:py-1.5 [&_th]:pr-3 [&_th]:text-left [&_ul]:list-disc [&_ul]:space-y-1 [&_ul]:pl-5'

const isImageName = (name: string) => /\.(png|jpe?g)$/i.test(name)

export function FileCard({ file, state = 'done', children }: { file: TurnFile; state?: 'done' | 'error'; children?: ReactNode }) {
  return (
    <Attachment size="sm" state={state} className="max-w-60 bg-card">
      <AttachmentMedia variant={file.preview ? 'image' : 'icon'}>
        {file.preview ? <img src={file.preview} alt="" /> : isImageName(file.name) ? <ImageIcon /> : <FileText />}
      </AttachmentMedia>
      <AttachmentContent>
        <AttachmentTitle>{file.name}</AttachmentTitle>
        <AttachmentDescription>{formatBytes(file.size)}</AttachmentDescription>
      </AttachmentContent>
      {children}
    </Attachment>
  )
}

/** An attached picture is shown as a picture; it opens larger on click. */
function SentFile({ file, flagged }: { file: TurnFile; flagged: boolean }) {
  if (!file.preview) return <FileCard file={file} state={flagged ? 'error' : 'done'} />
  return (
    <Dialog>
      <DialogTrigger
        className={cn(
          'block overflow-hidden rounded-xl border bg-muted transition-transform duration-200 outline-none hover:scale-[1.02] focus-visible:ring-3 focus-visible:ring-ring/50',
          flagged && 'border-block/60 ring-1 ring-block/30',
        )}
        aria-label={`Open ${file.name}`}
      >
        <img src={file.preview} alt={file.name} className="h-32 max-w-56 object-cover" />
      </DialogTrigger>
      <DialogContent className="sm:max-w-lg">
        <DialogTitle className="pr-8 break-all">{file.name}</DialogTitle>
        <img src={file.preview} alt={file.name} className="max-h-[70svh] w-full rounded-lg border object-contain" />
      </DialogContent>
    </Dialog>
  )
}

function Action({ label, onClick, children }: { label: string; onClick: () => void; children: ReactNode }) {
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <Button variant="ghost" size="icon-sm" className="text-muted-foreground" aria-label={label} onClick={onClick}>
          {children}
        </Button>
      </TooltipTrigger>
      <TooltipContent side="bottom">{label}</TooltipContent>
    </Tooltip>
  )
}

function CopyAction({ text }: { text: string }) {
  const [copied, setCopied] = useState(false)
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text)
      setCopied(true)
      setTimeout(() => setCopied(false), 1500)
    } catch {
      /* the text stays selectable on screen */
    }
  }
  return (
    <Action label={copied ? 'Copied' : 'Copy'} onClick={() => void copy()}>
      {copied ? <Check /> : <Copy />}
    </Action>
  )
}

/** What was checked and how each input came out. Rule names are never shown here. */
function CheckTrace({ turn, response }: { turn: Turn; response: ChatResponse }) {
  const inputs = [
    ...(turn.prompt ? [{ key: 'your message', label: 'Your message' }] : []),
    ...turn.files.map((f) => ({ key: f.name, label: f.name })),
  ]
  const combined = response.flagged_inputs.includes('the message together with its files')
  const clean = response.status === 'allowed'
  const files = turn.files.length
  const summary = [turn.prompt ? 'your message' : null, files ? `${files} file${files === 1 ? '' : 's'}` : null]
    .filter(Boolean)
    .join(' and ')
  return (
    <ChainOfThought>
      <ChainOfThoughtStep defaultOpen={!clean}>
        <ChainOfThoughtTrigger
          leftIcon={
            clean ? (
              <ShieldCheck className="size-4 text-safe" />
            ) : (
              <ShieldAlert className={cn('size-4', response.status === 'blocked' ? 'text-block' : 'text-flag')} />
            )
          }
        >
          Checked {summary}
        </ChainOfThoughtTrigger>
        <ChainOfThoughtContent>
          {inputs.map((input) => {
            const bad = response.flagged_inputs.includes(input.key)
            return (
              <ChainOfThoughtItem key={input.key} className="flex items-center gap-2">
                {bad ? <OctagonX className="size-3.5 shrink-0 text-block" /> : <CircleCheck className="size-3.5 shrink-0 text-safe" />}
                <span className="min-w-0 wrap-anywhere">
                  {input.label}: {bad ? 'stopped by the filter' : 'nothing found'}
                </span>
              </ChainOfThoughtItem>
            )
          })}
          {combined ? (
            <ChainOfThoughtItem className="flex items-center gap-2">
              <OctagonX className="size-3.5 shrink-0 text-block" /> The message and files read together: stopped by the filter
            </ChainOfThoughtItem>
          ) : null}
        </ChainOfThoughtContent>
      </ChainOfThoughtStep>
    </ChainOfThought>
  )
}

function Verdict({ response, fresh }: { response: ChatResponse; fresh: boolean }) {
  const where = response.flagged_inputs.join(', ')
  if (response.status === 'blocked') {
    return (
      <SystemMessage
        variant="error"
        icon={<OctagonX className="size-4" />}
        className="border-block/30 bg-block-muted text-block dark:border-block/30 dark:text-block"
        role="alert"
      >
        <span className="block font-medium">Given input has malicious content</span>
        <span className="mt-1 block text-foreground">
          It was not sent to the assistant. Found in {where}. The message has been recorded for the administrator.
        </span>
      </SystemMessage>
    )
  }
  return (
    <>
      {response.status === 'warning' ? (
        <SystemMessage
          variant="warning"
          icon={<TriangleAlert className="size-4" />}
          className="border-flag/30 bg-flag-muted text-flag dark:border-flag/30 dark:text-flag"
        >
          <span className="block font-medium">This input looks suspicious</span>
          <span className="mt-1 block text-foreground">Check {where}. It has been recorded for review.</span>
        </SystemMessage>
      ) : null}
      {response.reply ? (
        fresh ? (
          <ResponseStream textStream={response.reply} mode="fade" speed={45} className="leading-relaxed" />
        ) : (
          <Suspense fallback={<p className="leading-relaxed">{response.reply}</p>}>
            <Markdown className={PROSE}>{response.reply}</Markdown>
          </Suspense>
        )
      ) : null}
    </>
  )
}

export function TurnView({
  turn,
  pending = false,
  fresh = false,
  onRetry,
  onEdit,
}: {
  turn: Turn
  pending?: boolean
  /** True only for a reply that has just arrived, so it is revealed once. */
  fresh?: boolean
  onRetry?: () => void
  onEdit?: () => void
}) {
  const count = turn.files.length
  const { response } = turn
  return (
    <div className="space-y-4">
      <Message align="end" className="group/user">
        <MessageContent className="items-end gap-2">
          {count ? (
            <div className="flex flex-wrap justify-end gap-2">
              {turn.files.map((file, i) => (
                <SentFile key={`${file.name}-${i}`} file={file} flagged={Boolean(response?.flagged_inputs.includes(file.name))} />
              ))}
            </div>
          ) : null}
          {turn.prompt ? (
            <div className="flex w-full items-center justify-end gap-1">
              {onEdit || onRetry ? (
                <div className="flex shrink-0 gap-0.5 transition-opacity duration-200 md:opacity-0 md:group-focus-within/user:opacity-100 md:group-hover/user:opacity-100">
                  <CopyAction text={turn.prompt} />
                  {onEdit ? (
                    <Action label="Edit and resend" onClick={onEdit}>
                      <Pencil />
                    </Action>
                  ) : null}
                </div>
              ) : null}
              <Bubble variant="secondary" align="end" className="min-w-0">
                <BubbleContent className="rounded-3xl px-4 py-2.5 text-[0.9375rem] whitespace-pre-wrap">{turn.prompt}</BubbleContent>
              </Bubble>
            </div>
          ) : null}
        </MessageContent>
      </Message>

      <Message className="gap-3">
        <span className="grid size-7 shrink-0 place-items-center rounded-full border bg-card" aria-hidden>
          <LogoMark className="size-4" />
        </span>
        <MessageContent aria-live="polite" className="gap-3 pt-1 text-[0.9375rem]">
          {response ? (
            <div className="space-y-3 animate-in slide-in-from-bottom-1 duration-300 motion-reduce:animate-none">
              <CheckTrace turn={turn} response={response} />
              <Verdict response={response} fresh={fresh} />
              {onRetry || response.reply ? (
                <div className="-ml-1.5 flex gap-0.5">
                  {response.reply ? <CopyAction text={response.reply} /> : null}
                  {onRetry ? (
                    <Action label="Check again" onClick={onRetry}>
                      <RotateCcw />
                    </Action>
                  ) : null}
                </div>
              ) : null}
            </div>
          ) : pending ? (
            <div className="flex items-center gap-3" role="status">
              <Loader variant="typing" size="sm" />
              <TextShimmer duration={2}>
                {`Checking ${[turn.prompt ? 'your message' : null, count ? `${count} file${count === 1 ? '' : 's'}` : null].filter(Boolean).join(' and ')}`}
              </TextShimmer>
            </div>
          ) : (
            <div className="space-y-2">
              <p className="flex items-start gap-2 text-muted-foreground">
                {turn.stopped ? <CircleStop className="mt-1 size-4 shrink-0" /> : <WifiOff className="mt-1 size-4 shrink-0 text-block" />}
                <span>
                  {turn.stopped
                    ? 'You stopped this check, so no reply was produced.'
                    : turn.error
                      ? `This message could not be checked, so it was not sent. ${turn.error}`
                      : 'This check was interrupted before it finished.'}
                </span>
              </p>
              {onRetry ? (
                <Button size="sm" variant="outline" onClick={onRetry}>
                  <RotateCcw /> Try again
                </Button>
              ) : null}
            </div>
          )}
        </MessageContent>
      </Message>
    </div>
  )
}
