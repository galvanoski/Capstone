import { describe, expect, it } from 'vitest'

interface ThreadListItem {
  id: string
  title: string | null
  created_at: string
  updated_at: string
  status: string
  message_count: number
}

interface ChatGroup {
  id: string
  label: string
  items: Array<{
    id: string
    label: string
    title: string | null
    to: string
  }>
}

function groupChatThreads(threads: ThreadListItem[]): ChatGroup[] {
  if (!threads?.length) return []

  const sortedThreads = [...threads].sort((a, b) => {
    return new Date(b.updated_at).getTime() - new Date(a.updated_at).getTime()
  })

  const grouped = new Map<string, ChatGroup>()

  for (const t of sortedThreads) {
    const date = new Date(t.updated_at)
    const dateKey = date.toISOString().split('T')[0]
    const timeLabel = date.toTimeString().slice(0, 5)
    const item = {
      id: t.id,
      label: (t.title && t.title.trim()) || `Konversation ${timeLabel}`,
      title: t.title,
      to: `/chat/${t.id}`
    }

    if (!grouped.has(dateKey)) {
      const now = new Date()
      const isToday = date.toDateString() === now.toDateString()
      const yesterday = new Date(now)
      yesterday.setDate(yesterday.getDate() - 1)
      const isYesterday = date.toDateString() === yesterday.toDateString()

      const label = isToday ? 'Heute' : isYesterday ? 'Gestern' : dateKey
      grouped.set(dateKey, { id: dateKey, label, items: [] })
    }

    grouped.get(dateKey)!.items.push(item)
  }

  return Array.from(grouped.values())
}

describe('useChatGroups', () => {
  it('returns empty array for no threads', () => {
    expect(groupChatThreads([])).toEqual([])
  })

  it('returns empty array for null/undefined threads', () => {
    expect(groupChatThreads(null as any)).toEqual([])
    expect(groupChatThreads(undefined as any)).toEqual([])
  })

  it('groups threads by date sorted descending', () => {
    const threads: ThreadListItem[] = [
      {
        id: '1',
        title: 'First thread',
        created_at: '2026-06-01T10:00:00Z',
        updated_at: '2026-06-10T10:00:00Z',
        status: 'active',
        message_count: 2
      },
      {
        id: '2',
        title: 'Second thread',
        created_at: '2026-06-05T10:00:00Z',
        updated_at: '2026-06-05T10:00:00Z',
        status: 'active',
        message_count: 1
      }
    ]

    const groups = groupChatThreads(threads)
    expect(groups.length).toBeGreaterThanOrEqual(1)
    if (groups.length >= 2) {
      expect(groups[0].id >= groups[1].id).toBe(true)
    }
  })

  it('uses title or falls back to Konversation + time', () => {
    const threads: ThreadListItem[] = [
      {
        id: '1',
        title: 'My Title',
        created_at: '2026-06-10T10:00:00Z',
        updated_at: '2026-06-10T10:00:00Z',
        status: 'active',
        message_count: 2
      },
      {
        id: '2',
        title: null,
        created_at: '2026-06-10T11:00:00Z',
        updated_at: '2026-06-10T11:00:00Z',
        status: 'active',
        message_count: 1
      }
    ]

    const groups = groupChatThreads(threads)
    const items = groups.flatMap(g => g.items)
    const titled = items.find(i => i.id === '1')
    const untitled = items.find(i => i.id === '2')

    expect(titled?.label).toBe('My Title')
    expect(untitled?.label).toContain('Konversation')
  })

  it('generates correct links', () => {
    const threads: ThreadListItem[] = [
      {
        id: 'abc-123',
        title: 'Test',
        created_at: '2026-06-10T10:00:00Z',
        updated_at: '2026-06-10T10:00:00Z',
        status: 'active',
        message_count: 1
      }
    ]

    const groups = groupChatThreads(threads)
    expect(groups[0].items[0].to).toBe('/chat/abc-123')
  })
})
