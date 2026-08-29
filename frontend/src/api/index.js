import axios from 'axios'

const api = axios.create({
    baseURL: '/api',
    timeout: 300000  // 5 minutes default timeout
})

const SHORT_REQUEST_TIMEOUT = 10000
const HEALTH_REQUEST_TIMEOUT = 8000

// Lightweight in-memory cache for deduping frequent GET requests.
const responseCache = new Map()
const inflightRequests = new Map()

const buildCacheKey = (namespace, params = {}) =>
    `${namespace}:${JSON.stringify(params || {})}`

const getCachedResponse = async (cacheKey, fetcher, options = {}) => {
    const { ttlMs = 0, force = false } = options
    const now = Date.now()

    if (!force) {
        const cached = responseCache.get(cacheKey)
        if (cached && (ttlMs <= 0 || now - cached.timestamp <= ttlMs)) {
            return cached.data
        }

        const inflight = inflightRequests.get(cacheKey)
        if (inflight) {
            return inflight
        }
    }

    const requestPromise = (async () => {
        const data = await fetcher()
        responseCache.set(cacheKey, {
            data,
            timestamp: Date.now()
        })
        return data
    })()

    inflightRequests.set(cacheKey, requestPromise)

    try {
        return await requestPromise
    } finally {
        if (inflightRequests.get(cacheKey) === requestPromise) {
            inflightRequests.delete(cacheKey)
        }
    }
}

const invalidateCache = (namespacePrefix = '') => {
    if (!namespacePrefix) {
        responseCache.clear()
        inflightRequests.clear()
        return
    }

    for (const key of responseCache.keys()) {
        if (key.startsWith(namespacePrefix)) {
            responseCache.delete(key)
        }
    }

    for (const key of inflightRequests.keys()) {
        if (key.startsWith(namespacePrefix)) {
            inflightRequests.delete(key)
        }
    }
}

// Request interceptor
api.interceptors.request.use(
    config => {
        return config
    },
    error => {
        return Promise.reject(error)
    }
)

// Response interceptor
api.interceptors.response.use(
    response => response.data,
    error => {
        console.error('API Error:', error)
        return Promise.reject(error)
    }
)

// Health check
export const checkApiHealth = () => api.get('/health', { timeout: HEALTH_REQUEST_TIMEOUT })

// Data API
export const dataApi = {
    listSources: () => api.get('/data/sources'),
    listFiles: (options = {}) => api.get('/data/files', { timeout: SHORT_REQUEST_TIMEOUT, ...options }),
    getNames: (codes = []) => api.get('/data/names', {
        timeout: SHORT_REQUEST_TIMEOUT,
        params: { codes },
        paramsSerializer: { indexes: null }
    }),
    switchSource: (sourceId) => api.post(`/data/sources/${sourceId}/switch`),
    listStocks: (params) => api.get('/data/stocks', { params }),
    searchStocks: (keyword) => api.get('/data/stocks/search', { params: { keyword } }),
    checkStock: (code) => api.get(`/data/stocks/${code}/check`),
    downloadStock: (data) => api.post('/data/stocks/download', data),
    processStock: (data) => api.post('/data/stocks/process', data),
    updateStock: (code, adjust = 'hfq') => api.post(`/data/stocks/${code}/update`, null, { params: { adjust } }),
    getStockData: (code, params) => api.get(`/data/stocks/${code}`, { params }),
    getStockPreview: (code, dataset) => api.get(`/data/stocks/${code}/preview`, { params: { dataset } }),
    getIndicators: () => api.get('/data/indicators')
}

// Training API
export const trainingApi = {
    start: (config) => api.post('/training/start', config),
    profileModel: (payload) => api.post('/training/model-profile', payload),
    stop: (sessionId) => api.post(`/training/${sessionId}/stop`),
    resume: (sessionId, config) => api.post(`/training/${sessionId}/resume`, config),
    getStatus: (sessionId) => api.get(`/training/${sessionId}/status`),
    listSessions: (options = {}) => api.get('/training/sessions', { timeout: SHORT_REQUEST_TIMEOUT, ...options }),
    getMetrics: (sessionId) => api.get(`/training/${sessionId}/metrics`),
    getDetail: (sessionId) => api.get(`/training/${sessionId}/detail`),
    delete: (sessionId) => api.delete(`/training/${sessionId}`),
    deleteFailedSessions: async () => {
        const result = await api.delete('/training/sessions/failed')
        invalidateCache('training-sessions:')
        return result
    },
    getLossChart: (sessionId) => api.get(`/training/${sessionId}/loss-chart`),
    getEpisode: (sessionId, episodeNum) => api.get(`/training/${sessionId}/episode/${episodeNum}`)
}

// Backtest API - with configurable timeout
export const backtestApi = {
    run: (config, timeout = 300000) => api.post('/backtest/run', config, { timeout }),
    runRange: (config, timeout = 300000) => api.post('/backtest/run-range', config, { timeout }),
    // Async backtest with progress
    startAsync: (config) => api.post('/backtest/start-async', config),
    cancel: (sessionId) => api.post(`/backtest/${sessionId}/cancel`),
    cancelAndDelete: (sessionId) => api.post(`/backtest/${sessionId}/cancel-and-delete`),
    delete: async (sessionId) => {
        const result = await api.delete(`/backtest/${sessionId}`)
        invalidateCache('backtest-history:')
        return result
    },
    getStatus: (sessionId) => api.get(`/backtest/${sessionId}/status`),
    getRunning: () => api.get('/backtest/running'),
    getKlineData: (stockCode, dataset = 'raw', startDate = null, endDate = null) =>
        api.get(`/backtest/kline/${stockCode}`, {
            params: { dataset, start_date: startDate, end_date: endDate }
        }),
    getResults: (logDir, episode) => api.get(`/backtest/results/${logDir}`, { params: { episode } }),
    getAssetChart: (logDir) => api.get(`/backtest/chart/asset/${logDir}`),
    getActionsChart: (logDir) => api.get(`/backtest/chart/actions/${logDir}`),
    getRewardChart: (logDir) => api.get(`/backtest/chart/reward/${logDir}`),
    getWinrateChart: (logDir, params) => api.get(`/backtest/chart/winrate/${logDir}`, { params }),
    listLogs: () => api.get('/backtest/logs'),
    getSessionDetail: (sessionId) => api.get(`/backtest/session/${sessionId}`),
    getActionDetail: (sessionId, params) => api.get(`/backtest/${sessionId}/action`, { params }),
    // LLM data for recovery
    getLlmData: (sessionId, params = {}) => api.get(`/backtest/${sessionId}/llm-data`, { params }),
    // Resume backtest
    resume: (sessionId) => api.post(`/backtest/resume/${sessionId}`),
    // History and full results (new)
    listHistory: (params = {}, options = {}) =>
        getCachedResponse(
            buildCacheKey('backtest-history', params),
            () => api.get('/backtest/history', { params }),
            { ttlMs: 10000, ...options }
        ),
    getFullResult: (sessionId) => api.get(`/backtest/${sessionId}/full-result`),
    getStepData: (sessionId, params) => api.get(`/backtest/${sessionId}/step-data`, { params }),
    // Streaming history for recovery after reconnection
    getStreamingHistory: (sessionId, params) => api.get(`/backtest/${sessionId}/streaming-history`, { params })
}

// Benchmark API
export const benchmarkApi = {
    getCoscoPreset: () => api.get('/benchmark/presets/cosco-601919-regime-v1'),
    startRun: (config) => api.post('/benchmark/run', config, { timeout: SHORT_REQUEST_TIMEOUT }),
    listRuns: (options = {}) => api.get('/benchmark/runs', { timeout: SHORT_REQUEST_TIMEOUT, ...options }),
    getRun: (runId) => api.get(`/benchmark/runs/${runId}`, { timeout: SHORT_REQUEST_TIMEOUT })
}

// Models API
export const modelsApi = {
    list: (options = {}) => api.get('/models', { timeout: SHORT_REQUEST_TIMEOUT, ...options }),
    get: (name) => api.get(`/models/${name}`),
    delete: (name) => api.delete(`/models/${name}`),
    copy: (name, newName) => api.post(`/models/${name}/copy`, null, { params: { new_name: newName } }),
    getByEnv: (envName) => api.get(`/models/by-env/${envName}`)
}

// Validation API
export const validationApi = {
    predictHistory: (config) => api.post('/validation/predict-history', config),
    predictNext: (config) => api.post('/validation/predict-next', config),
    availableData: () => api.get('/validation/available-data'),
    // LLM Validation methods
    startLlmValidation: (config) => api.post('/validation/start', config),
    getValidationStatus: (sessionId) => api.get(`/validation/${sessionId}/status`),
    cancelValidation: (sessionId) => api.post(`/validation/${sessionId}/cancel`),
    getValidationResult: (sessionId) => api.get(`/validation/${sessionId}/result`),
    listValidations: () => api.get('/validation/list')
}

// LLM Configuration API
export const llmApi = {
    // Legacy single config
    getConfig: () => api.get('/llm/config'),
    saveConfig: (config) => api.post('/llm/config', config),
    testConnection: (config) => api.post('/llm/test', config),
    // System prompt management
    getSystemPrompt: (profileId = null) => {
        const url = profileId ? `/llm/system-prompt?profile_id=${profileId}` : '/llm/system-prompt';
        return api.get(url);
    },
    saveSystemPrompt: (systemPrompt, profileId = null) => {
        const url = profileId ? `/llm/system-prompt?profile_id=${profileId}` : '/llm/system-prompt';
        return api.post(url, { system_prompt: systemPrompt, profile_id: profileId });
    },
    listModels: () => api.get('/llm/models'),
    // Profile management
    listProfiles: (options = {}) =>
        getCachedResponse(
            buildCacheKey('llm-profiles', { list: true }),
            () => api.get('/llm/profiles'),
            { ttlMs: 30000, ...options }
        ),
    getProfile: (id) => api.get(`/llm/profiles/${id}`),
    createProfile: async (data) => {
        const result = await api.post('/llm/profiles', data)
        invalidateCache('llm-profiles:')
        return result
    },
    updateProfile: async (id, data) => {
        const result = await api.put(`/llm/profiles/${id}`, data)
        invalidateCache('llm-profiles:')
        return result
    },
    deleteProfile: async (id) => {
        const result = await api.delete(`/llm/profiles/${id}`)
        invalidateCache('llm-profiles:')
        return result
    },
    testProfileConnection: (id) => api.post(`/llm/profiles/${id}/test`)
}

// Portfolio API
export const portfolioApi = {
    // Training
    startTraining: (config) => api.post('/portfolio/training/start', config),
    stopTraining: (sessionId) => api.post(`/portfolio/training/${sessionId}/stop`),
    resumeTraining: (sessionId, config) => api.post(`/portfolio/training/${sessionId}/resume`, config),
    getTrainingStatus: (sessionId) => api.get(`/portfolio/training/${sessionId}/status`),
    listSessions: (options = {}) => api.get('/portfolio/training/sessions', { timeout: SHORT_REQUEST_TIMEOUT, ...options }),
    getMetrics: (sessionId, options = {}) => api.get(`/portfolio/training/${sessionId}/metrics`, options),
    getEpisode: (sessionId, episodeNum) => api.get(`/portfolio/training/${sessionId}/episode/${episodeNum}`),
    deleteSession: async (sessionId) => {
        const result = await api.delete(`/portfolio/training/${sessionId}`)
        invalidateCache('portfolio-sessions:')
        return result
    },
    // Delete all failed sessions
    deleteFailedSessions: async () => {
        const result = await api.delete('/portfolio/sessions/failed')
        invalidateCache('portfolio-sessions:')
        return result
    },
    // Scoring
    scoreStocks: (request) => api.post('/portfolio/score', request),
    // Recommendation
    getRecommendation: (request) => api.post('/portfolio/recommend', request),
    // Backtest
    startBacktest: (config) => api.post('/portfolio/backtest/start', config),
    // Models
    listModels: (options = {}) => api.get('/portfolio/models/list', { timeout: SHORT_REQUEST_TIMEOUT, ...options })
}

// Training SSE connection - uses EventSource for Server-Sent Events
export const createBacktestSSE = (sessionId, callbacks = {}) => {
    let eventSource = null
    let reconnectTimer = null
    let lastEventId = null
    let isConnected = false
    let isManualClose = false
    const maxReconnectAttempts = 10
    let reconnectAttempts = 0
    const reconnectDelay = 1000

    const connect = () => {
        const url = `/api/backtest/stream/${sessionId}` + (lastEventId ? `?since_event_id=${encodeURIComponent(lastEventId)}` : '')

        eventSource = new EventSource(url)

        eventSource.onopen = () => {
            console.log('[Backtest SSE] Connected, session:', sessionId)
            isConnected = true
            isManualClose = false
            reconnectAttempts = 0
            if (callbacks.onOpen) {
                callbacks.onOpen()
            }
        }

        eventSource.onmessage = (event) => {
            try {
                const data = JSON.parse(event.data)
                lastEventId = data.event_id
                // Fallback handler for unnamed/default events.
                // Named "progress" events are handled by addEventListener below.
                if (data.type === 'heartbeat') {
                    return
                }
                if (callbacks.onProgress && data.payload) {
                    callbacks.onProgress(data.payload)
                }
            } catch (e) {
                console.error('[Backtest SSE] Failed to parse message:', e)
            }
        }

        eventSource.addEventListener('progress', (event) => {
            try {
                const data = JSON.parse(event.data)
                lastEventId = data.event_id
                if (callbacks.onProgress && data.payload) {
                    callbacks.onProgress(data.payload)
                }
            } catch (e) {
                console.error('[Backtest SSE] Failed to parse progress:', e)
            }
        })

        eventSource.addEventListener('completed', (event) => {
            try {
                const data = JSON.parse(event.data)
                lastEventId = data.event_id
                if (callbacks.onComplete) {
                    callbacks.onComplete(data.payload)
                }
            } catch (e) {
                console.error('[Backtest SSE] Failed to parse completed:', e)
            }
        })

        eventSource.addEventListener('error', (event) => {
            console.error('[Backtest SSE] Error event:', event)
            if (callbacks.onError) {
                callbacks.onError(new Error('SSE connection error'))
            }
        })

        eventSource.onerror = (error) => {
            console.error('[Backtest SSE] Connection error:', error)
            isConnected = false

            // Auto-reconnect unless manually closed
            if (!isManualClose && reconnectAttempts < maxReconnectAttempts) {
                reconnectAttempts++
                console.log(`[Backtest SSE] Reconnecting (${reconnectAttempts}/${maxReconnectAttempts})...`)
                if (callbacks.onReconnect) {
                    callbacks.onReconnect({ attempt: reconnectAttempts, maxAttempts: maxReconnectAttempts })
                }
                if (eventSource) {
                    eventSource.close()
                    eventSource = null
                }
                reconnectTimer = setTimeout(connect, reconnectDelay * reconnectAttempts)
                return
            }

            if (!isManualClose && callbacks.onClose) {
                callbacks.onClose({ code: -1, reason: 'SSE reconnect failed' })
            }
        }
    }

    const close = () => {
        isManualClose = true
        if (reconnectTimer) {
            clearTimeout(reconnectTimer)
            reconnectTimer = null
        }
        if (eventSource) {
            eventSource.close()
            eventSource = null
        }
        isConnected = false
    }

    connect()

    return {
        close,
        isConnected: () => isConnected,
        getLastEventId: () => lastEventId
    }
}

// Validation SSE connection - alternative to WebSocket
export const createValidationSSE = (sessionId, callbacks = {}) => {
    const baseUrl = window.location.origin
    const url = `${baseUrl}/api/validation/stream/${sessionId}`

    let eventSource = null
    let lastEventId = null
    let isConnected = false

    const connect = () => {
        // Add Last-Event-ID header for reconnection recovery
        if (lastEventId) {
            eventSource = new EventSource(`${url}?since_event_id=${encodeURIComponent(lastEventId)}`)
        } else {
            eventSource = new EventSource(url)
        }

        eventSource.onopen = () => {
            isConnected = true
            console.log('[Validation SSE] Connected:', sessionId)
            callbacks.onOpen?.()
        }

        eventSource.onmessage = (event) => {
            try {
                const data = JSON.parse(event.data)
                lastEventId = data.event_id

                // Handle different event types
                if (data.type === 'progress') {
                    callbacks.onProgress?.(data.payload)
                } else if (data.type === 'completed') {
                    callbacks.onComplete?.(data.payload)
                } else if (data.type === 'error') {
                    callbacks.onError?.(new Error(data.payload.message || 'SSE error'))
                }
            } catch (e) {
                console.error('[Validation SSE] Parse error:', e)
            }
        }

        // Handle named events
        eventSource.addEventListener('progress', (event) => {
            try {
                const data = JSON.parse(event.data)
                lastEventId = data.event_id
                callbacks.onProgress?.(data.payload)
            } catch (e) {
                console.error('[Validation SSE] Progress parse error:', e)
            }
        })

        eventSource.addEventListener('completed', (event) => {
            try {
                const data = JSON.parse(event.data)
                lastEventId = data.event_id
                callbacks.onComplete?.(data.payload)
            } catch (e) {
                console.error('[Validation SSE] Completed parse error:', e)
            }
        })

        eventSource.addEventListener('error', (event) => {
            try {
                const data = JSON.parse(event.data)
                callbacks.onError?.(new Error(data.payload?.message || 'SSE error'))
            } catch (e) {
                console.error('[Validation SSE] Error event:', e)
            }
        })

        eventSource.onerror = (e) => {
            isConnected = false
            console.log('[Validation SSE] Error:', e)
            callbacks.onError?.(new Error('SSE connection error'))

            // Reconnect after delay
            if (callbacks.onReconnecting) {
                callbacks.onReconnecting()
                setTimeout(connect, 3000)
            }
        }
    }

    connect()

    return {
        close: () => {
            if (eventSource) {
                eventSource.close()
                eventSource = null
                isConnected = false
            }
        },
        isConnected: () => isConnected,
        getLastEventId: () => lastEventId
    }
}

// Training SSE connection - uses EventSource for Server-Sent Events
export const createTrainingSSE = (sessionId, callbacks = {}) => {
    let eventSource = null
    let reconnectTimer = null
    let lastEventId = null
    let isConnected = false
    let isManualClose = false
    const maxReconnectAttempts = 10
    let reconnectAttempts = 0
    const reconnectDelay = 1000

    const connect = () => {
        if (isManualClose) return
        if (eventSource) {
            eventSource.close()
            eventSource = null
        }

        const url = `/api/training/stream/${sessionId}` + (lastEventId ? `?since_event_id=${encodeURIComponent(lastEventId)}` : '')

        eventSource = new EventSource(url)

        eventSource.onopen = () => {
            console.log('[Training SSE] Connected, session:', sessionId)
            isConnected = true
            isManualClose = false
            reconnectAttempts = 0
            if (callbacks.onOpen) {
                callbacks.onOpen()
            }
        }

        eventSource.onmessage = (event) => {
            try {
                const data = JSON.parse(event.data)
                lastEventId = data.event_id
                if (callbacks.onProgress) {
                    callbacks.onProgress(data.payload)
                }
            } catch (e) {
                console.error('[Training SSE] Failed to parse message:', e)
            }
        }

        eventSource.addEventListener('completed', (event) => {
            try {
                const data = JSON.parse(event.data)
                lastEventId = data.event_id
                if (callbacks.onComplete) {
                    callbacks.onComplete(data.payload)
                }
            } catch (e) {
                console.error('[Training SSE] Failed to parse completed:', e)
            }
        })

        eventSource.addEventListener('error', (event) => {
            console.error('[Training SSE] Error event:', event)
            if (callbacks.onError) {
                callbacks.onError(new Error('SSE connection error'))
            }
        })

        eventSource.onerror = (error) => {
            console.error('[Training SSE] Connection error:', error)
            isConnected = false

            if (callbacks.onClose) {
                callbacks.onClose({ code: -1, reason: 'SSE error' })
            }

            // Auto-reconnect unless manually closed
            if (!isManualClose && reconnectAttempts < maxReconnectAttempts) {
                reconnectAttempts++
                console.log(`[Training SSE] Reconnecting (${reconnectAttempts}/${maxReconnectAttempts})...`)
                if (callbacks.onReconnecting) {
                    callbacks.onReconnecting(reconnectAttempts, maxReconnectAttempts)
                }
                if (eventSource) {
                    eventSource.close()
                    eventSource = null
                }
                reconnectTimer = setTimeout(connect, reconnectDelay * reconnectAttempts)
            } else if (!isManualClose && reconnectAttempts >= maxReconnectAttempts) {
                if (callbacks.onReconnectFailed) {
                    callbacks.onReconnectFailed()
                }
            }
        }
    }

    const close = () => {
        isManualClose = true
        if (reconnectTimer) {
            clearTimeout(reconnectTimer)
            reconnectTimer = null
        }
        if (eventSource) {
            eventSource.close()
            eventSource = null
        }
        isConnected = false
    }

    connect()

    return {
        close,
        isConnected: () => isConnected,
        getLastEventId: () => lastEventId
    }
}

// Portfolio Training SSE connection - uses EventSource for Server-Sent Events
export const createPortfolioSSE = (sessionId, callbacks = {}) => {
    let eventSource = null
    let reconnectTimer = null
    let lastEventId = null
    let isConnected = false
    let isManualClose = false
    const maxReconnectAttempts = 10
    let reconnectAttempts = 0
    const reconnectDelay = 1000

    const connect = () => {
        const url = `/api/portfolio/training/stream/${sessionId}` + (lastEventId ? `?since_event_id=${encodeURIComponent(lastEventId)}` : '')

        eventSource = new EventSource(url)

        eventSource.onopen = () => {
            console.log('[Portfolio SSE] Connected, session:', sessionId)
            isConnected = true
            isManualClose = false
            reconnectAttempts = 0
            if (callbacks.onOpen) {
                callbacks.onOpen()
            }
        }

        eventSource.onmessage = (event) => {
            try {
                const data = JSON.parse(event.data)
                lastEventId = data.event_id
                if (callbacks.onProgress) {
                    callbacks.onProgress(data.payload)
                }
            } catch (e) {
                console.error('[Portfolio SSE] Failed to parse message:', e)
            }
        }

        eventSource.addEventListener('completed', (event) => {
            try {
                const data = JSON.parse(event.data)
                lastEventId = data.event_id
                if (callbacks.onComplete) {
                    callbacks.onComplete(data.payload)
                }
            } catch (e) {
                console.error('[Portfolio SSE] Failed to parse completed:', e)
            }
        })

        eventSource.onerror = (error) => {
            console.error('[Portfolio SSE] Connection error:', error)
            isConnected = false

            // Auto-reconnect unless manually closed
            if (!isManualClose && reconnectAttempts < maxReconnectAttempts) {
                reconnectAttempts++
                console.log(`[Portfolio SSE] Reconnecting (${reconnectAttempts}/${maxReconnectAttempts})...`)
                if (callbacks.onReconnecting) {
                    callbacks.onReconnecting(reconnectAttempts, maxReconnectAttempts)
                }
                if (eventSource) {
                    eventSource.close()
                    eventSource = null
                }
                reconnectTimer = setTimeout(connect, reconnectDelay * reconnectAttempts)
                return
            }

            if (callbacks.onClose) {
                callbacks.onClose({ code: -1, reason: 'SSE error' })
            }
            if (callbacks.onError) {
                callbacks.onError(new Error('SSE connection error'))
            }
        }
    }

    const close = () => {
        isManualClose = true
        if (reconnectTimer) {
            clearTimeout(reconnectTimer)
            reconnectTimer = null
        }
        if (eventSource) {
            eventSource.close()
            eventSource = null
        }
        isConnected = false
    }

    connect()

    return {
        close,
        isConnected: () => isConnected,
        getLastEventId: () => lastEventId
    }
}

// Rule Backtest API
export const ruleBacktestApi = {
    listTemplates: () => api.get('/rule-backtest/templates'),
    getTemplate: (templateId) => api.get(`/rule-backtest/templates/${templateId}`),
    run: (payload) => api.post('/rule-backtest/run', payload, { timeout: 300000 }),
}

export const strategyRadarApi = {
    start: (payload) => api.post('/strategy-radar/start', payload),
    listSessions: () => api.get('/strategy-radar/sessions'),
    getStatus: (sessionId) => api.get(`/strategy-radar/${sessionId}/status`),
    getResult: (sessionId) => api.get(`/strategy-radar/${sessionId}/result`),
    getRanking: (sessionId, params = {}) => api.get(`/strategy-radar/${sessionId}/ranking`, { params }),
    cancel: (sessionId) => api.post(`/strategy-radar/${sessionId}/cancel`),
    delete: (sessionId) => api.delete(`/strategy-radar/${sessionId}`)
}

export const createStrategyRadarSSE = (sessionId, callbacks = {}) => {
    const eventSource = new EventSource(`/api/strategy-radar/stream/${sessionId}`)
    const handle = (event, type) => {
        let data = null
        try {
            data = JSON.parse(event.data)
        } catch {
            data = event.data
        }
        callbacks.onEvent?.(data, type)
        callbacks[type]?.(data)
    }
    ;['started', 'progress', 'completed', 'cancelled', 'error'].forEach(type => {
        eventSource.addEventListener(type, event => handle(event, type))
    })
    eventSource.onerror = (event) => callbacks.onError?.(event)
    return {
        close: () => eventSource.close(),
        eventSource
    }
}

export default api
