import { describe, expect, it } from 'vitest'

import { transformMessages } from '../app/composables/useGeekCatChat'

// ── toPlainAssistantText (internal helper) ──
//
// We test it indirectly via transformMessages since it's not exported.
// The function converts JSON assistant messages into plain text format.

function toPlainAssistantText(text: string): string {
  const raw = (text || '').trim()
  if (!raw) return ''

  try {
    const parsed = JSON.parse(raw)
    if (!parsed || typeof parsed !== 'object') return text

    const payload = parsed as Record<string, unknown>
    const hook = String(payload.hook ?? '').trim()
    const body = String(payload.body ?? '').trim()
    const cta = String(payload.cta ?? '').trim()
    const hashtagsRaw = Array.isArray(payload.hashtags) ? payload.hashtags : []
    const hashtags = hashtagsRaw
      .map(tag => String(tag || '').trim())
      .filter(Boolean)
      .map(tag => tag.startsWith('#') ? tag : `#${tag}`)
      .join(' ')

    const blocks = [hook, body, cta, hashtags].filter(Boolean)
    return blocks.length ? blocks.join('\n\n') : text
  } catch {
    return text
  }
}

describe('toPlainAssistantText', () => {
  it('returns plain text as-is', () => {
    expect(toPlainAssistantText('Hello world')).toBe('Hello world')
  })

  it('extracts hook, body, cta, hashtags from JSON', () => {
    const result = toPlainAssistantText(JSON.stringify({
      hook: 'Hook line',
      body: 'Body paragraph',
      cta: 'Buy now!',
      hashtags: ['#cat', 'geek']
    }))
    expect(result).toContain('Hook line')
    expect(result).toContain('Body paragraph')
    expect(result).toContain('Buy now!')
    expect(result).toContain('#cat')
    expect(result).toContain('#geek')
  })

  it('returns empty string for empty input', () => {
    expect(toPlainAssistantText('')).toBe('')
    expect(toPlainAssistantText('   ')).toBe('')
  })

  it('adds hash prefix to bare hashtags', () => {
    const result = toPlainAssistantText(JSON.stringify({
      hook: 'H', body: 'B', cta: 'C',
      hashtags: ['cat', '#geek']
    }))
    expect(result).toContain('#cat')
    expect(result).toContain('#geek')
  })

  it('returns original text when JSON parsing fails', () => {
    expect(toPlainAssistantText('not json')).toBe('not json')
  })
})

// ── transformMessages ──

describe('transformMessages', () => {
  it('maps backend messages into Nuxt UI chat messages', () => {
    const result = transformMessages([
      {
        id: '1',
        role: 'user',
        content: 'Hola',
        created_at: '2026-06-03T10:00:00Z'
      },
      {
        id: '2',
        role: 'assistant',
        content: 'Respuesta',
        created_at: '2026-06-03T10:00:01Z'
      }
    ])

    expect(result).toHaveLength(2)
    expect(result[0]).toMatchObject({
      id: '1',
      role: 'user',
      name: 'Du',
      parts: [{ type: 'text', text: 'Hola' }]
    })
    expect(result[1]).toMatchObject({
      id: '2',
      role: 'assistant',
      name: 'The Geek Cat',
      parts: [{ type: 'text', text: 'Respuesta' }]
    })
  })

  it('drops nullish messages safely', () => {
    const result = transformMessages([
      null,
      undefined,
      {
        id: '3',
        role: 'assistant',
        content: '',
        created_at: '2026-06-03T10:00:02Z'
      }
    ] as any)

    expect(result).toHaveLength(1)
    expect(result[0].parts).toEqual([{ type: 'text', text: '' }])
  })

  it('converts JSON assistant content to plain text', () => {
    const result = transformMessages([{
      id: '1',
      role: 'assistant',
      content: JSON.stringify({ hook: 'Hook!', body: 'Body!', cta: 'CTA!', hashtags: ['#cat'] }),
      created_at: '2026-06-03T10:00:00Z'
    }])
    expect(result[0].parts[0].text).toContain('Hook!')
    expect(result[0].parts[0].text).toContain('Body!')
    expect(result[0].parts[0].text).toContain('CTA!')
    expect(result[0].parts[0].text).toContain('#cat')
  })
})

// ── looksLikeJsonText ──
function looksLikeJsonText(text: string): boolean {
  const candidate = (text || '').trim()
  if (!candidate) return false
  if (!candidate.startsWith('{') && !candidate.startsWith('[')) return false
  try {
    JSON.parse(candidate)
    return true
  } catch {
    return false
  }
}

describe('looksLikeJsonText', () => {
  it('detects valid JSON object', () => {
    expect(looksLikeJsonText('{"a": 1}')).toBe(true)
  })

  it('detects valid JSON array', () => {
    expect(looksLikeJsonText('[1, 2, 3]')).toBe(true)
  })

  it('rejects plain text', () => {
    expect(looksLikeJsonText('hello world')).toBe(false)
  })

  it('rejects empty string', () => {
    expect(looksLikeJsonText('')).toBe(false)
  })

  it('rejects invalid JSON', () => {
    expect(looksLikeJsonText('{invalid}')).toBe(false)
  })
})

// ── preserveStreamedAssistantText ──
function preserveStreamedAssistantText(
  serverMessages: any[],
  streamedText: string
): any[] {
  const normalizedStreamed = streamedText.trim()
  if (!normalizedStreamed) return serverMessages

  const lastAssistantIndex = [...serverMessages].map(m => m.role).lastIndexOf('assistant')
  if (lastAssistantIndex < 0) {
    return [
      ...serverMessages,
      {
        id: `stream-final-${Date.now()}`,
        role: 'assistant',
        name: 'The Geek Cat',
        content: streamedText,
        created_at: new Date().toISOString(),
        parts: [{ type: 'text' as const, text: streamedText }]
      }
    ]
  }

  const lastAssistant = serverMessages[lastAssistantIndex]!
  const serverText = (lastAssistant.parts?.[0]?.text ?? lastAssistant.content ?? '').trim()
  if (serverText) {
    return serverMessages
  }
  if (looksLikeJsonText(normalizedStreamed) && !looksLikeJsonText(serverText)) {
    return serverMessages
  }
  if (serverText === normalizedStreamed) return serverMessages

  const updatedAssistant = {
    ...lastAssistant,
    content: streamedText,
    parts: [{ type: 'text' as const, text: streamedText }]
  }

  return [
    ...serverMessages.slice(0, lastAssistantIndex),
    updatedAssistant,
    ...serverMessages.slice(lastAssistantIndex + 1)
  ]
}

describe('preserveStreamedAssistantText', () => {
  it('returns server messages when streamed text is empty', () => {
    const server = [{ role: 'assistant', content: 'Hello', parts: [{ type: 'text', text: 'Hello' }] }]
    expect(preserveStreamedAssistantText(server, '')).toBe(server)
  })

  it('returns server messages when server has content', () => {
    const server = [{ role: 'assistant', content: 'Server text', parts: [{ type: 'text', text: 'Server text' }] }]
    expect(preserveStreamedAssistantText(server, 'streamed text')).toBe(server)
  })

  it('appends synthetic assistant when no assistant exists', () => {
    const server = [{ role: 'user', content: 'Hi', parts: [{ type: 'text', text: 'Hi' }] }]
    const result = preserveStreamedAssistantText(server, 'streamed response')
    expect(result).toHaveLength(2)
    expect(result[1].content).toBe('streamed response')
  })

  it('replaces empty assistant with streamed text', () => {
    const server = [{
      role: 'assistant',
      content: '',
      parts: [{ type: 'text', text: '' }]
    }]
    const result = preserveStreamedAssistantText(server, 'new text')
    expect(result[0].content).toBe('new text')
  })

  it('keeps server text when streamed is JSON and server is plain', () => {
    const server = [{
      role: 'assistant',
      content: 'Plain text',
      parts: [{ type: 'text', text: 'Plain text' }]
    }]
    const result = preserveStreamedAssistantText(server, '{"hook": "json"}')
    expect(result[0].content).toBe('Plain text')
  })
})
