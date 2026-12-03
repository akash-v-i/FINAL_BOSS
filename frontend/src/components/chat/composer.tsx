import { useRef, type RefObject } from 'react'
import { ArrowUp, FlaskConical, Paperclip, Plus, Square, X } from 'lucide-react'
import { FileCard } from '@/components/chat/turn'
import { AttachmentAction, AttachmentActions } from '@/components/ui/attachment'
import { Button } from '@/components/ui/button'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu'
import { Kbd } from '@/components/ui/kbd'
import { PromptInput, PromptInputAction, PromptInputActions, PromptInputTextarea } from '@/components/ui/prompt-input'
import type { TurnFile } from '@/lib/chat-store'
import { SAMPLES, type Sample } from '@/lib/samples'

export const MAX_FILES = 4
export const MAX_PROMPT = 8000
export const EXTENSIONS = ['.png', '.jpg', '.jpeg', '.pdf', '.txt', '.md', '.csv', '.json', '.log']

export interface Picked extends TurnFile {
  key: string
  file: File
}

export function Composer({
  draft,
  onDraft,
  picked,
  onAdd,
  onRemove,
  onSample,
  onSubmit,
  onStop,
  busy,
  inputRef,
}: {
  draft: string
  onDraft: (value: string) => void
  picked: Picked[]
  onAdd: (files: File[]) => void
  onRemove: (key: string) => void
  onSample: (sample: Sample) => void
  onSubmit: () => void
  onStop: () => void
  busy: boolean
  /** Lets the page put the cursor back in the box. */
  inputRef: RefObject<HTMLTextAreaElement | null>
}) {
  const picker = useRef<HTMLInputElement>(null)
  const ready = Boolean(draft.trim() || picked.length)

  return (
    <div className="space-y-2">
      <input
        ref={picker}
        type="file"
        multiple
        accept={EXTENSIONS.join(',')}
        className="hidden"
        data-testid="chat-file-input"
        onChange={(e) => {
          onAdd(Array.from(e.target.files ?? []))
          e.target.value = ''
        }}
      />
      <PromptInput
        value={draft}
        onValueChange={onDraft}
        onSubmit={onSubmit}
        isLoading={busy}
        className="rounded-3xl bg-card transition-[border-color,box-shadow] duration-200 focus-within:border-ring/60 focus-within:shadow-[0_8px_24px_-16px_oklch(0_0_0/0.35)]"
      >
        {picked.length ? (
          <ul className="flex flex-wrap gap-2 p-1" aria-label="Attached files">
            {picked.map((p) => (
              <li key={p.key} onClick={(e) => e.stopPropagation()} className="animate-in zoom-in-95 duration-200">
                <FileCard file={p}>
                  <AttachmentActions>
                    <AttachmentAction aria-label={`Remove ${p.name}`} onClick={() => onRemove(p.key)}>
                      <X />
                    </AttachmentAction>
                  </AttachmentActions>
                </FileCard>
              </li>
            ))}
          </ul>
        ) : null}
        <PromptInputTextarea
          ref={(el) => {
            inputRef.current = el
          }}
          aria-label="Message"
          placeholder="Ask anything"
          maxLength={MAX_PROMPT}
          autoFocus
          className="px-3 text-base text-foreground disabled:bg-transparent md:text-[0.9375rem] dark:bg-transparent dark:disabled:bg-transparent"
          onPaste={(e) => {
            const files = Array.from(e.clipboardData.files)
            if (files.length) {
              e.preventDefault()
              onAdd(files)
            }
          }}
        />
        <PromptInputActions className="justify-between pt-1">
          <div onClick={(e) => e.stopPropagation()} className="flex items-center gap-1">
            <DropdownMenu>
              <DropdownMenuTrigger asChild>
                <Button variant="ghost" size="icon" className="rounded-full" aria-label="Add files" disabled={busy}>
                  <Plus />
                </Button>
              </DropdownMenuTrigger>
              <DropdownMenuContent align="start" className="w-64">
                <DropdownMenuItem onSelect={() => picker.current?.click()}>
                  <Paperclip /> Upload images or documents
                </DropdownMenuItem>
                <DropdownMenuSeparator />
                <DropdownMenuLabel className="text-xs font-normal text-muted-foreground">Try the filter with a sample</DropdownMenuLabel>
                {SAMPLES.map((sample) => (
                  <DropdownMenuItem key={sample.id} onSelect={() => onSample(sample)}>
                    <FlaskConical /> {sample.label}
                  </DropdownMenuItem>
                ))}
              </DropdownMenuContent>
            </DropdownMenu>
            {draft.length > MAX_PROMPT * 0.8 ? (
              <span className="font-mono text-xs text-muted-foreground tabular-nums">
                {draft.length}/{MAX_PROMPT}
              </span>
            ) : null}
          </div>
          {busy ? (
            <PromptInputAction tooltip="Stop">
              <Button size="icon" className="rounded-full" aria-label="Stop" onClick={onStop}>
                <Square className="size-3 fill-current" />
              </Button>
            </PromptInputAction>
          ) : (
            <PromptInputAction tooltip="Check and send">
              <Button size="icon" className="rounded-full" aria-label="Send message" disabled={!ready} onClick={onSubmit}>
                <ArrowUp />
              </Button>
            </PromptInputAction>
          )}
        </PromptInputActions>
      </PromptInput>
      <p className="flex flex-wrap items-center justify-center gap-x-3 gap-y-1 text-center text-xs text-muted-foreground">
        <span className="hidden items-center gap-1.5 sm:inline-flex">
          <Kbd>Enter</Kbd> send <Kbd>Shift</Kbd> <Kbd>Enter</Kbd> new line
        </span>
        <span>Blocked and suspicious messages are kept for the administrator.</span>
      </p>
    </div>
  )
}
