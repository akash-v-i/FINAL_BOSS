export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

/** 0..1 -> "78%". Whole percent; below 1% shows "<1%" so a real nonzero score never reads as zero. */
export function formatPercent(value: number): string {
  if (value > 0 && value < 0.005) return '<1%'
  return `${Math.round(value * 100)}%`
}

export function formatScore(value: number | null | undefined): string {
  return value == null ? 'n/a' : value.toFixed(2)
}

export function formatDateTime(iso: string): string {
  return new Date(iso).toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  })
}

export function formatRelative(iso: string): string {
  const seconds = Math.round((Date.now() - new Date(iso).getTime()) / 1000)
  if (seconds < 45) return 'just now'
  const minutes = Math.round(seconds / 60)
  if (minutes < 60) return `${minutes} min ago`
  const hours = Math.round(minutes / 60)
  if (hours < 24) return `${hours} h ago`
  return `${Math.round(hours / 24)} d ago`
}

export function shortId(id: string): string {
  return id.slice(0, 8)
}
