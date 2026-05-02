/**
 * SSE Client Tests
 */

import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { SSEClient } from '@/streaming/sse-client.js'

describe('SSEClient', () => {
  let client
  let mockFetch

  beforeEach(() => {
    // Mock fetch
    mockFetch = vi.fn()
    global.fetch = mockFetch
  })

  afterEach(() => {
    if (client) {
      client.close()
    }
    vi.clearAllMocks()
  })

  it('should create SSEClient with default options', () => {
    client = new SSEClient({
      url: '/api/test/sse',
    })

    expect(client.url).toBe('/api/test/sse')
    expect(client.staleTimeout).toBe(45000)
    expect(client.maxReconnectAttempts).toBe(10)
    expect(client.reconnectDelay).toBe(1000)
  })

  it('should create SSEClient with custom options', () => {
    client = new SSEClient({
      url: '/api/test/sse',
      staleTimeout: 60000,
      maxReconnectAttempts: 5,
      reconnectDelay: 2000,
    })

    expect(client.staleTimeout).toBe(60000)
    expect(client.maxReconnectAttempts).toBe(5)
    expect(client.reconnectDelay).toBe(2000)
  })

  it('should return current state', () => {
    client = new SSEClient({
      url: '/api/test/sse',
      lastEventId: 'session1:50',
    })

    client.isConnected = true
    client.lastMessageTime = Date.now() - 10000

    const state = client.getState()

    expect(state.isConnected).toBe(true)
    expect(state.lastEventId).toBe('session1:50')
    expect(state.timeSinceLastMessage).toBe(10000)
    expect(state.isStale).toBe(false)
  })

  it('should return stale state when no message received', () => {
    client = new SSEClient({
      url: '/api/test/sse',
      staleTimeout: 1000,
    })

    client.isConnected = true
    client.lastMessageTime = Date.now() - 2000

    const state = client.getState()

    expect(state.isConnected).toBe(true)
    expect(state.isStale).toBe(true)
  })

  it('should set lastEventId correctly', () => {
    client = new SSEClient({
      url: '/api/test/sse',
    })

    client.setLastEventId('session1:100')

    expect(client.lastEventId).toBe('session1:100')
  })

  it('should create correct URL with lastEventId', async () => {
    // Mock AbortController
    const mockAbort = vi.fn()
    global.AbortController = class AbortController {
      constructor() {
        this.signal = {}
      }
      abort() {
        mockAbort()
      }
    }

    // Mock successful response with immediate stream end
    const mockReader = {
      read: vi.fn().mockResolvedValue({ done: true }),
      releaseLock: vi.fn(),
    }

    mockFetch.mockResolvedValue({
      ok: true,
      body: {
        getReader: () => mockReader,
      },
    })

    const onOpen = vi.fn()

    client = new SSEClient({
      url: '/api/test/sse',
      lastEventId: 'session1:100',
      callbacks: { onOpen },
    })

    await client.connect()

    // Check that fetch was called with the correct URL
    expect(mockFetch).toHaveBeenCalledWith(
      expect.stringContaining('since_event_id=session1%3A100'),
      expect.any(Object)
    )
  })

  it('should process event data correctly', () => {
    client = new SSEClient({
      url: '/api/test/sse',
    })

    // Test internal event parsing
    client._processEvent('id: session1:123\nevent: progress\ndata: {"step": 1}\n\n')

    // The processEvent method updates lastEventId and calls onMessage
    expect(client.lastEventId).toBe('session1:123')
  })

  it('should handle empty data', () => {
    const onMessage = vi.fn()

    client = new SSEClient({
      url: '/api/test/sse',
      callbacks: { onMessage },
    })

    // Process event with empty data - should still be called with null data
    client._processEvent('id: test:1\nevent: heartbeat\ndata: \n\n')

    // Should call onMessage even for empty data (with null payload)
    expect(onMessage).toHaveBeenCalled()
    expect(onMessage).toHaveBeenCalledWith(
      expect.objectContaining({
        id: 'test:1',
        event: 'heartbeat',
      })
    )
  })

  it('should update lastMessageTime on event', () => {
    client = new SSEClient({
      url: '/api/test/sse',
    })

    const beforeTime = Date.now() - 1000

    client._processEvent('id: test:1\nevent: progress\ndata: {"test": true}\n\n')

    expect(client.lastMessageTime).toBeGreaterThanOrEqual(beforeTime)
  })

  it('should handle sticky packets correctly', () => {
    client = new SSEClient({
      url: '/api/test/sse',
    })

    // Simulate sticky packet processing
    client._processChunk('id: test:1\nevent: progress\ndata: {"step": 1}\n\nid: test:2\nevent: progress\ndata: {"step": 2}\n\n')

    expect(client.buffer).toBe('')
  })

  it('should handle split packets correctly', () => {
    client = new SSEClient({
      url: '/api/test/sse',
    })

    // First chunk - incomplete
    client._processChunk('id: test:1\nevent: progress\ndata: {"step": ')

    expect(client.buffer).toContain('step":')

    // Second chunk - completes the event
    client._processChunk('1}\n\n')

    expect(client.buffer).toBe('')
  })
})
