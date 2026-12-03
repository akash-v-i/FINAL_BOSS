import { useCallback, useEffect, useState } from 'react'
import type { ChatResponse } from '@/types'

export interface TurnFile {
  name: string
  size: number
  /** Small data URL for images, so the sender still sees them after a reload. */
  preview?: string
}

export interface Turn {
  id: string
  prompt: string
  files: TurnFile[]
  createdAt?: string
  response?: ChatResponse
  error?: string
  stopped?: boolean
}

export interface Conversation {
  id: string
  title: string
  createdAt: string
  updatedAt: string
  turns: Turn[]
}

const MAX_CONVERSATIONS = 60

function load(key: string): Conversation[] {
  try {
    const parsed = JSON.parse(localStorage.getItem(key) ?? '[]')
    return Array.isArray(parsed) ? parsed : []
  } catch {
    return []
  }
}

function save(key: string, list: Conversation[]) {
  try {
    localStorage.setItem(key, JSON.stringify(list))
  } catch {
    // Storage is full or blocked: keep the history without the pictures.
    try {
      const lighter = list.map((c) => ({
        ...c,
        turns: c.turns.map((t) => ({ ...t, files: t.files.map(({ name, size }) => ({ name, size })) })),
      }))
      localStorage.setItem(key, JSON.stringify(lighter))
    } catch {
      /* history then lasts only as long as the page */
    }
  }
}

export function titleFor(turn: Pick<Turn, 'prompt' | 'files'>): string {
  const text = turn.prompt.replace(/\s+/g, ' ').trim() || turn.files[0]?.name || 'New chat'
  return text.length > 48 ? `${text.slice(0, 47).trimEnd()}…` : text
}

/** Chat history, kept in this browser only and separately for each signed-in user. */
export function useConversations(owner: string) {
  const key = `aegis-chats:${owner}`
  const [state, setState] = useState(() => ({ key, list: load(key) }))
  if (state.key !== key) setState({ key, list: load(key) })

  useEffect(() => save(state.key, state.list), [state])

  const change = useCallback(
    (next: (list: Conversation[]) => Conversation[]) => setState((s) => ({ key: s.key, list: next(s.list) })),
    [],
  )

  const addTurn = useCallback(
    (conversationId: string, turn: Turn) =>
      change((list) => {
        const now = new Date().toISOString()
        const found = list.find((c) => c.id === conversationId)
        const conversation: Conversation = found
          ? { ...found, updatedAt: now, turns: [...found.turns, turn] }
          : { id: conversationId, title: titleFor(turn), createdAt: now, updatedAt: now, turns: [turn] }
        return [conversation, ...list.filter((c) => c.id !== conversationId)].slice(0, MAX_CONVERSATIONS)
      }),
    [change],
  )

  const updateTurn = useCallback(
    (conversationId: string, turnId: string, patch: Partial<Turn>) =>
      change((list) =>
        list.map((c) =>
          c.id === conversationId ? { ...c, turns: c.turns.map((t) => (t.id === turnId ? { ...t, ...patch } : t)) } : c,
        ),
      ),
    [change],
  )

  const rename = useCallback(
    (id: string, title: string) => change((list) => list.map((c) => (c.id === id ? { ...c, title } : c))),
    [change],
  )

  const remove = useCallback((id: string) => change((list) => list.filter((c) => c.id !== id)), [change])

  return { conversations: state.list, addTurn, updateTurn, rename, remove }
}

/** Conversations bucketed the way a chat history is usually read. */
export function groupByAge(list: Conversation[], now = new Date()) {
  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime()
  const day = 86_400_000
  const groups: { label: string; since: number; items: Conversation[] }[] = [
    { label: 'Today', since: startOfToday, items: [] },
    { label: 'Yesterday', since: startOfToday - day, items: [] },
    { label: 'Previous 7 days', since: startOfToday - 7 * day, items: [] },
    { label: 'Older', since: -Infinity, items: [] },
  ]
  for (const conversation of [...list].sort((a, b) => b.updatedAt.localeCompare(a.updatedAt))) {
    groups.find((g) => new Date(conversation.updatedAt).getTime() >= g.since)?.items.push(conversation)
  }
  return groups.filter((g) => g.items.length)
}

/** A 160px preview of an image file, small enough to keep in local storage. */
export async function makePreview(file: File): Promise<string | undefined> {
  if (!file.type.startsWith('image/')) return undefined
  try {
    const bitmap = await createImageBitmap(file)
    const scale = Math.min(1, 320 / Math.max(bitmap.width, bitmap.height))
    const canvas = document.createElement('canvas')
    canvas.width = Math.max(1, Math.round(bitmap.width * scale))
    canvas.height = Math.max(1, Math.round(bitmap.height * scale))
    canvas.getContext('2d')?.drawImage(bitmap, 0, 0, canvas.width, canvas.height)
    bitmap.close()
    return canvas.toDataURL('image/webp', 0.75)
  } catch {
    return undefined
  }
}
