import { useCallback, useEffect, useRef, useState } from 'react'
import { useNavigate, useParams } from 'react-router-dom'
import { ChevronDown, Download, Pencil, ShieldCheck, SquarePen, Trash2, Upload } from 'lucide-react'
import { toast } from 'sonner'
import { ApiError, sendChat } from '@/api/client'
import { useMe } from '@/api/hooks'
import { ChatSidebar } from '@/components/chat/chat-sidebar'
import { Composer, EXTENSIONS, MAX_FILES, type Picked } from '@/components/chat/composer'
import { greeting, Suggestions } from '@/components/chat/empty-state'
import { TurnView } from '@/components/chat/turn'
import { useViewer } from '@/components/chat/viewer'
import { LogoMark } from '@/components/logo'
import { ThemeToggle } from '@/components/theme-toggle'
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from '@/components/ui/alert-dialog'
import { Button } from '@/components/ui/button'
import { Command, CommandDialog, CommandEmpty, CommandGroup, CommandInput, CommandItem, CommandList } from '@/components/ui/command'
import { Dialog, DialogContent, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuSeparator, DropdownMenuTrigger } from '@/components/ui/dropdown-menu'
import { FileUpload, FileUploadContent } from '@/components/ui/file-upload'
import { HoverCard, HoverCardContent, HoverCardTrigger } from '@/components/ui/hover-card'
import { Input } from '@/components/ui/input'
import {
  MessageScroller,
  MessageScrollerButton,
  MessageScrollerContent,
  MessageScrollerItem,
  MessageScrollerProvider,
  MessageScrollerViewport,
} from '@/components/ui/message-scroller'
import { SidebarInset, SidebarProvider, SidebarTrigger } from '@/components/ui/sidebar'
import { makePreview, useConversations, type Conversation, type Turn } from '@/lib/chat-store'
import type { Sample } from '@/lib/samples'

function download(conversation: Conversation) {
  const lines = conversation.turns.map((t) => {
    const files = t.files.length ? `\nFiles: ${t.files.map((f) => f.name).join(', ')}` : ''
    const answer = t.response ? (t.response.status === 'blocked' ? t.response.message : (t.response.reply ?? '')) : 'No reply.'
    return `## You\n\n${t.prompt}${files}\n\n## Aegis\n\n${answer}`
  })
  const url = URL.createObjectURL(new Blob([`# ${conversation.title}\n\n${lines.join('\n\n')}\n`], { type: 'text/markdown' }))
  const a = document.createElement('a')
  a.href = url
  a.download = 'aegis-chat.md'
  a.click()
  URL.revokeObjectURL(url)
}

export default function ChatPage() {
  const { chatId } = useParams()
  const navigate = useNavigate()
  const viewer = useViewer()
  const { data: me } = useMe()
  const { conversations, addTurn, updateTurn, rename, remove } = useConversations(viewer.id)
  const active = conversations.find((c) => c.id === chatId)

  const [draft, setDraft] = useState('')
  const [picked, setPicked] = useState<Picked[]>([])
  const [pending, setPending] = useState<ReadonlySet<string>>(new Set())
  const [fresh, setFresh] = useState<string | null>(null)
  const [searching, setSearching] = useState(false)
  const [renaming, setRenaming] = useState<{ id: string; title: string } | null>(null)
  const [deleting, setDeleting] = useState<Conversation | null>(null)

  const inputRef = useRef<HTMLTextAreaElement>(null)
  /** Files of messages sent since the page loaded, so they can be sent again. */
  const sent = useRef(new Map<string, File[]>())
  const aborts = useRef(new Map<string, AbortController>())

  const busy = Boolean(active?.turns.some((t) => pending.has(t.id)))

  const newChat = useCallback(() => {
    navigate('/chat')
    setDraft('')
    setPicked([])
    inputRef.current?.focus()
  }, [navigate])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!(e.ctrlKey || e.metaKey)) return
      if (e.key.toLowerCase() === 'k') {
        e.preventDefault()
        setSearching((open) => !open)
      } else if (e.shiftKey && e.key.toLowerCase() === 'o') {
        e.preventDefault()
        newChat()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [newChat])

  const addFiles = async (files: File[]) => {
    const usable = files.filter((f) => EXTENSIONS.some((ext) => f.name.toLowerCase().endsWith(ext)))
    if (usable.length < files.length) toast.error('Only PNG, JPEG, PDF and plain-text files can be checked.')
    const room = Math.max(0, MAX_FILES - picked.length)
    if (usable.length > room) toast.error(`Attach at most ${MAX_FILES} files.`)
    const added = await Promise.all(
      usable.slice(0, room).map(async (file) => ({
        key: crypto.randomUUID(),
        file,
        name: file.name,
        size: file.size,
        preview: await makePreview(file),
      })),
    )
    setPicked((current) => [...current, ...added].slice(0, MAX_FILES))
    inputRef.current?.focus()
  }

  const addSample = async (sample: Sample) => {
    try {
      await addFiles([await sample.make()])
      setDraft((d) => d || 'What does this image contain?')
    } catch {
      toast.error('The sample could not be generated in this browser.')
    }
  }

  const check = async (conversationId: string, turn: Turn, files: File[]) => {
    const controller = new AbortController()
    aborts.current.set(turn.id, controller)
    setPending((p) => new Set(p).add(turn.id))
    updateTurn(conversationId, turn.id, { response: undefined, error: undefined, stopped: false })
    try {
      const response = await sendChat(turn.prompt, files, controller.signal)
      setFresh(turn.id)
      updateTurn(conversationId, turn.id, { response })
    } catch (error) {
      if (controller.signal.aborted) updateTurn(conversationId, turn.id, { stopped: true })
      else updateTurn(conversationId, turn.id, { error: error instanceof ApiError ? error.message : 'The server did not answer.' })
    } finally {
      aborts.current.delete(turn.id)
      setPending((p) => {
        const next = new Set(p)
        next.delete(turn.id)
        return next
      })
    }
  }

  const submit = () => {
    const prompt = draft.trim()
    if (busy || (!prompt && picked.length === 0)) return
    const conversationId = active?.id ?? crypto.randomUUID()
    const turn: Turn = {
      id: crypto.randomUUID(),
      prompt,
      files: picked.map(({ name, size, preview }) => ({ name, size, preview })),
      createdAt: new Date().toISOString(),
    }
    const files = picked.map((p) => p.file)
    sent.current.set(turn.id, files)
    addTurn(conversationId, turn)
    if (conversationId !== chatId) navigate(`/chat/${conversationId}`)
    setDraft('')
    setPicked([])
    void check(conversationId, turn, files)
  }

  const stop = () => active?.turns.forEach((t) => aborts.current.get(t.id)?.abort())

  const retryFor = (conversationId: string, turn: Turn) => {
    const files = sent.current.get(turn.id) ?? (turn.files.length ? null : [])
    if (busy || !files) return undefined
    return () => void check(conversationId, turn, files)
  }

  const composer = (
    <Composer
      draft={draft}
      onDraft={setDraft}
      picked={picked}
      onAdd={(files) => void addFiles(files)}
      onRemove={(key) => setPicked((list) => list.filter((p) => p.key !== key))}
      onSample={(s) => void addSample(s)}
      onSubmit={submit}
      onStop={stop}
      busy={busy}
      inputRef={inputRef}
    />
  )

  return (
    <SidebarProvider>
      <ChatSidebar
        conversations={conversations}
        activeId={active?.id}
        isAdmin={Boolean(me?.is_admin)}
        onNew={newChat}
        onSearch={() => setSearching(true)}
        onRename={(c) => setRenaming({ id: c.id, title: c.title })}
        onDelete={setDeleting}
      />
      <SidebarInset className="h-svh min-w-0 overflow-hidden">
        <FileUpload onFilesAdded={(files) => void addFiles(files)} accept={EXTENSIONS.join(',')} disabled={busy}>
          <header className="flex h-14 shrink-0 items-center gap-1 px-3">
            <SidebarTrigger aria-label="Toggle chat history" />
            {active ? (
              <DropdownMenu>
                <DropdownMenuTrigger asChild>
                  <Button variant="ghost" size="sm" className="min-w-0 shrink">
                    <span className="truncate">{active.title}</span>
                    <ChevronDown />
                  </Button>
                </DropdownMenuTrigger>
                <DropdownMenuContent align="start" className="w-52">
                  <DropdownMenuItem onSelect={() => setRenaming({ id: active.id, title: active.title })}>
                    <Pencil /> Rename
                  </DropdownMenuItem>
                  <DropdownMenuItem onSelect={() => download(active)}>
                    <Download /> Download as Markdown
                  </DropdownMenuItem>
                  <DropdownMenuSeparator />
                  <DropdownMenuItem variant="destructive" onSelect={() => setDeleting(active)}>
                    <Trash2 /> Delete chat
                  </DropdownMenuItem>
                </DropdownMenuContent>
              </DropdownMenu>
            ) : null}
            <div className="ml-auto flex items-center gap-1">
              <HoverCard openDelay={100}>
                <HoverCardTrigger asChild>
                  <Button variant="outline" size="sm" className="rounded-full" aria-label="About the security check">
                    <ShieldCheck className="text-safe" /> <span className="hidden sm:inline">Protected</span>
                  </Button>
                </HoverCardTrigger>
                <HoverCardContent align="end" className="w-80 space-y-2 text-sm">
                  <p className="font-medium">Every message is checked first</p>
                  <p className="text-muted-foreground">
                    Your text, the words inside pictures, file metadata, hidden pixel data and hidden PDF text are read and
                    judged before an assistant sees them.
                  </p>
                  <p className="text-muted-foreground">No filter catches everything. Encrypted hidden data is not detected.</p>
                </HoverCardContent>
              </HoverCard>
              <Button variant="ghost" size="icon" aria-label="New chat" title="New chat (Ctrl Shift O)" onClick={newChat}>
                <SquarePen />
              </Button>
              <ThemeToggle />
            </div>
          </header>

          {!active ? (
            <div className="flex min-h-0 flex-1 flex-col overflow-y-auto px-4">
              <div className="m-auto w-full max-w-2xl space-y-6 py-6 animate-in slide-in-from-bottom-2 duration-500 motion-reduce:animate-none">
                <h1 className="flex items-center justify-center gap-3 text-center text-3xl font-semibold tracking-tight text-balance">
                  <LogoMark className="size-7 shrink-0" />
                  {greeting(viewer.firstName)}
                </h1>
                {composer}
                <Suggestions
                  onPick={(p) => {
                    setDraft(p)
                    inputRef.current?.focus()
                  }}
                  onSample={(s) => void addSample(s)}
                />
              </div>
            </div>
          ) : (
            <>
              <div className="min-h-0 flex-1">
                <MessageScrollerProvider key={active.id} autoScroll defaultScrollPosition="end">
                  <MessageScroller>
                    <MessageScrollerViewport>
                      <MessageScrollerContent className="mx-auto w-full max-w-3xl gap-6 px-4 py-4">
                        {active.turns.map((turn, i) => (
                          <MessageScrollerItem key={turn.id} messageId={turn.id}>
                            <TurnView
                              turn={turn}
                              pending={pending.has(turn.id)}
                              fresh={fresh === turn.id}
                              onRetry={i === active.turns.length - 1 ? retryFor(active.id, turn) : undefined}
                              onEdit={() => {
                                setDraft(turn.prompt)
                                inputRef.current?.focus()
                              }}
                            />
                          </MessageScrollerItem>
                        ))}
                      </MessageScrollerContent>
                    </MessageScrollerViewport>
                    <MessageScrollerButton />
                  </MessageScroller>
                </MessageScrollerProvider>
              </div>
              <div className="mx-auto w-full max-w-3xl shrink-0 px-4 pb-3">{composer}</div>
            </>
          )}

          <FileUploadContent>
            <div className="flex flex-col items-center gap-3 rounded-2xl border border-dashed bg-card px-12 py-10 text-center">
              <Upload className="size-6" aria-hidden />
              <p className="font-medium">Drop files to attach</p>
              <p className="text-sm text-muted-foreground">PNG, JPEG, PDF or plain text, up to {MAX_FILES}</p>
            </div>
          </FileUploadContent>
        </FileUpload>
      </SidebarInset>

      <CommandDialog open={searching} onOpenChange={setSearching} title="Search chats" description="Find a chat by its title or messages" className="top-[18svh] sm:max-w-xl">
        <Command>
          <CommandInput placeholder="Search chats" />
          <CommandList className="max-h-[50svh]">
            <CommandEmpty>No chat matches.</CommandEmpty>
            <CommandGroup>
              <CommandItem
                value="new chat"
                onSelect={() => {
                  setSearching(false)
                  newChat()
                }}
              >
                <SquarePen /> New chat
              </CommandItem>
              {conversations.map((c) => (
                <CommandItem
                  key={c.id}
                  value={`${c.title} ${c.turns.map((t) => t.prompt).join(' ')} ${c.id}`}
                  onSelect={() => {
                    setSearching(false)
                    navigate(`/chat/${c.id}`)
                  }}
                >
                  <span className="truncate">{c.title}</span>
                </CommandItem>
              ))}
            </CommandGroup>
          </CommandList>
        </Command>
      </CommandDialog>

      <Dialog open={renaming !== null} onOpenChange={(open) => !open && setRenaming(null)}>
        <DialogContent className="sm:max-w-sm">
          <DialogHeader>
            <DialogTitle>Rename chat</DialogTitle>
          </DialogHeader>
          <form
            className="space-y-4"
            onSubmit={(e) => {
              e.preventDefault()
              if (renaming?.title.trim()) rename(renaming.id, renaming.title.trim())
              setRenaming(null)
            }}
          >
            <Input
              aria-label="Chat name"
              value={renaming?.title ?? ''}
              maxLength={80}
              autoFocus
              onChange={(e) => setRenaming((r) => (r ? { ...r, title: e.target.value } : r))}
            />
            <DialogFooter>
              <Button type="button" variant="outline" onClick={() => setRenaming(null)}>
                Cancel
              </Button>
              <Button type="submit" disabled={!renaming?.title.trim()}>
                Save name
              </Button>
            </DialogFooter>
          </form>
        </DialogContent>
      </Dialog>

      <AlertDialog open={deleting !== null} onOpenChange={(open) => !open && setDeleting(null)}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>Delete this chat?</AlertDialogTitle>
            <AlertDialogDescription>
              “{deleting?.title}” will be removed from this browser. Records of blocked messages stay with the administrator.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>Keep chat</AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              onClick={() => {
                if (!deleting) return
                remove(deleting.id)
                if (deleting.id === chatId) navigate('/chat')
                setDeleting(null)
              }}
            >
              Delete chat
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </SidebarProvider>
  )
}
