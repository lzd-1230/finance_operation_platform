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
    apiGetMock,
    apiPostMock,
    apiPutMock,
    apiDeleteMock,
    requestUseMock,
    responseUseMock,
    createMock
  }
})

vi.mock('axios', () => ({
  default: {
    create: hoisted.createMock
  }
}))

describe('backtestApi.listHistory cache keys', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    vi.resetModules()
    hoisted.apiGetMock.mockResolvedValue({ sessions: [] })
  })

  it('isolates cache by agent_type parameter', async () => {
    const { backtestApi } = await import('../src/api/index.js')

    await backtestApi.listHistory({ limit: 20, terminal_only: true, agent_type: 'ppo' })
    await backtestApi.listHistory({ limit: 20, terminal_only: true, agent_type: 'ppo' })
    await backtestApi.listHistory({ limit: 20, terminal_only: true, agent_type: 'llm' })

    expect(hoisted.apiGetMock).toHaveBeenCalledTimes(2)
    expect(hoisted.apiGetMock.mock.calls[0][0]).toBe('/backtest/history')
    expect(hoisted.apiGetMock.mock.calls[0][1].params.agent_type).toBe('ppo')
    expect(hoisted.apiGetMock.mock.calls[1][1].params.agent_type).toBe('llm')
  })

  it('allows force refresh for current agent history', async () => {
    const { backtestApi } = await import('../src/api/index.js')
    const params = { limit: 20, terminal_only: true, agent_type: 'ppo' }

    await backtestApi.listHistory(params)
    await backtestApi.listHistory(params, { force: true })

    expect(hoisted.apiGetMock).toHaveBeenCalledTimes(2)
    expect(hoisted.apiGetMock.mock.calls[1][1].params.agent_type).toBe('ppo')
  })
})
