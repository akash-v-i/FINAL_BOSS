import { useRef, useState, type DragEvent } from 'react'
import { ImageUp } from 'lucide-react'
import { toast } from 'sonner'
import { cn } from '@/lib/utils'

const ACCEPTED = ['image/png', 'image/jpeg', 'application/pdf']
const MAX_BYTES = 25 * 1024 * 1024

export function UploadDropzone({
  onFile,
  disabled = false,
  className,
}: {
  onFile: (file: File) => void
  disabled?: boolean
  className?: string
}) {
  const [dragging, setDragging] = useState(false)
  const input = useRef<HTMLInputElement>(null)

  const accept = (files: FileList | null) => {
    const file = files?.[0]
    if (!file || disabled) return
    if (!ACCEPTED.includes(file.type)) {
      toast.error('Only PNG, JPEG and PDF files can be scanned.', { description: `"${file.name}" is ${file.type || 'an unknown type'}.` })
      return
    }
    if (file.size > MAX_BYTES) {
      toast.error('That file is over the 25 MB limit.')
      return
    }
    onFile(file)
  }

  const onDrop = (event: DragEvent<HTMLButtonElement>) => {
    event.preventDefault()
    setDragging(false)
    accept(event.dataTransfer.files)
  }

  return (
    <>
      <button
        type="button"
        disabled={disabled}
        onClick={() => input.current?.click()}
        onDragOver={(e) => {
          e.preventDefault()
          if (!disabled) setDragging(true)
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        className={cn(
          'flex w-full flex-col items-center justify-center gap-3 rounded-lg border border-dashed px-6 py-14 text-center',
          'transition-colors hover:bg-muted/50 disabled:pointer-events-none disabled:opacity-50',
          dragging && 'border-foreground/60 bg-muted',
          className,
        )}
      >
        <span className="grid size-10 place-items-center rounded-md border bg-card text-muted-foreground">
          <ImageUp className="size-5" aria-hidden />
        </span>
        <span className="space-y-1">
          <span className="block text-sm font-medium">Drop a file or choose one</span>
          <span className="block text-sm text-muted-foreground">PNG, JPEG or PDF, up to 25 MB</span>
        </span>
      </button>
      <input
        ref={input}
        type="file"
        accept={ACCEPTED.join(',')}
        className="sr-only"
        tabIndex={-1}
        aria-hidden
        onChange={(e) => {
          accept(e.target.files)
          e.target.value = ''
        }}
      />
    </>
  )
}
