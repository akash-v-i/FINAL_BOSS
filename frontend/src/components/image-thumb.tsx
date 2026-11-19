import { useState } from 'react'
import { ImageOff } from 'lucide-react'
import { thumbnailUrl } from '@/api/client'
import { cn } from '@/lib/utils'

const SIZE = { sm: 'size-9', md: 'size-16', lg: 'size-28' } as const

/** Thumbnail from the API; a plain icon if the file is gone, never a broken image. */
export function ImageThumb({
  jobId,
  alt,
  size = 'sm',
  className,
}: {
  jobId: string
  alt: string
  size?: keyof typeof SIZE
  className?: string
}) {
  const [failed, setFailed] = useState(false)
  const box = cn('shrink-0 rounded-md border bg-muted object-cover', SIZE[size], className)

  if (failed) {
    return (
      <span role="img" aria-label={alt} className={cn(box, 'grid place-items-center text-muted-foreground')}>
        <ImageOff className="size-4" aria-hidden />
      </span>
    )
  }
  return <img src={thumbnailUrl(jobId)} alt={alt} loading="lazy" onError={() => setFailed(true)} className={box} />
}
