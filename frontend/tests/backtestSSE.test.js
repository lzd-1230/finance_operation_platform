import { beforeEach, describe, expect, it, vi } from 'vitest'

const hoisted = vi.hoisted(() => {
  const apiGetMock = vi.fn()
  const apiPostMock = vi.fn()
  const apiPutMock = vi.fn()
  const apiDeleteMock = vi.fn()
  const requestUseMock = vi.fn()
  const responseUseMock = vi.fn()
  const createMock = vi.fn(() => ({
    get: apiGetMock,
    post: apiPostMock,
    put: apiPutMock,
    delete: apiDeleteMock,
    interceptors: {
      request: { use: requestUseMock },
      response: { use: responseUseMock }
    }
  }))
  return {
    createMock
  }
})

vi.mock('axios', () => ({
  default: {
    create: hoisted.createMock
  }
}))

class MockEventSource {
  static instances = []

  constructor(url) {
    this.url = url
    this.listeners = new Map()
    this.onopen = null
    this.onmessage = null
    this.onerror = null
    this.closed = false
    MockEventSource.instances.push(this)
  }

  addEventListener(type, callback) {
    const existing = this.listeners.get(type) || []
    existing.push(callback)
    this.listeners.set(type, existing)
  }

  emit(type, payload) {
    const event = { data: JSON.stringify(payload) }
    if (type === 'message' && this.onmessage) {
      this.onmessage(event)
    }
    const listeners = this.listeners.get(type) || []
    listeners.forEach(cb => cb(event))
  }

  close() {
    this.closed = true
  }
}

describe('createBacktestSSE progress handling', () => {
  beforeEach(() => {
    vi.resetModules()
    MockEventSource.instances.length = 0
    globalThis.EventSource = MockEventSource
  })

  it('handles named progress events', async () => {
    const { createBacktestSSE } = await import('../src/api/index.js')
    const onProgress = vi.fn()
    createBacktestSSE('abc123', { onProgress })

    const source = MockEventSource.instances[0]
    source.emit('progress', {
      event_id: 'abc123:1',
      payload: { current_step: 5, progress_percent: 12.5 }
    })

    expect(onProgress).toHaveBeenCalledTimes(1)
    expect(onProgress).toHaveBeenCalledWith({ current_step: 5, progress_percent: 12.5 })
  })

  it('ignores heartbeat events in default message handler', async () => {
    const { createBacktestSSE } = await import('../src/api/index.js')
    const onProgress = vi.fn()
    createBacktestSSE('abc123', { onProgress })

    const source = MockEventSource.instances[0]
    source.emit('message', {
      event_id: 'abc123:hb:1',
      type: 'heartbeat',
      payload: { interval: 15 }
    })
    source.emit('message', {
      event_id: 'abc123:2',
      payload: { current_step: 6 }
    })

    expect(onProgress).toHaveBeenCalledTimes(1)
    expect(onProgress).toHaveBeenCalledWith({ current_step: 6 })
  })
})
