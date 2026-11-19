import { cn } from '@/lib/utils'

/** A bit plane with one cell flipped: the thing the product looks for. */
export function LogoMark({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 24 24" aria-hidden className={cn('size-5', className)} fill="none">
      <rect x="2.5" y="2.5" width="19" height="19" rx="2.5" stroke="currentColor" strokeWidth="1.5" />
      <path d="M2.5 9h19M2.5 15.5h19M9 2.5v19M15.5 2.5v19" stroke="currentColor" strokeWidth="1" opacity="0.4" />
      <rect x="9.5" y="9.5" width="6" height="6" fill="currentColor" />
    </svg>
  )
}

export function Wordmark({ className }: { className?: string }) {
  return (
    <span className={cn('inline-flex items-center gap-2 font-semibold tracking-tight', className)}>
      <LogoMark />
      Aegis
    </span>
  )
}
