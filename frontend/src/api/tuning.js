/**
 * Prompt Tuning API
 */

import axios from 'axios'

const api = axios.create({
    baseURL: '/api',
    timeout: 300000  // 5 minutes for long-running tuning sessions
})

// Tuning API
export const tuningApi = {
    start: (config) => api.post('/tuning/start', config),
    startQuickTest: (backtestProfileId, judgeProfileId) => api.post('/tuning/quick-test', {
        backtest_profile_id: backtestProfileId,
        judge_profile_id: judgeProfileId
    }),
    listSessions: () => api.get('/tuning/sessions'),
    getSession: (id) => {
        if (!id) {
            return Promise.reject(new Error('Session ID is required'))
        }
        return api.get(`/tuning/sessions/${id}`)
    },
    stop: (id) => {
        if (!id) {
            return Promise.reject(new Error('Session ID is required'))
        }
        return api.post(`/tuning/sessions/${id}/stop`)
    },
    delete: (id, force = false) => {
        if (!id) {
            return Promise.reject(new Error('Session ID is required'))
        }
        return api.delete(`/tuning/sessions/${id}`, { params: { force } })
    },
    batchDelete: (sessionIds, force = false) => {
        if (!sessionIds || sessionIds.length === 0) {
            return Promise.reject(new Error('Session IDs are required'))
        }
        return api.post('/tuning/sessions/batch-delete', { session_ids: sessionIds, force })
    },
    getBestPrompt: (id) => {
        if (!id) {
            return Promise.reject(new Error('Session ID is required'))
        }
        return api.get(`/tuning/sessions/${id}/best-prompt`)
    },
    applyBestPrompt: (id, profileId) => {
        if (!id) {
            return Promise.reject(new Error('Session ID is required'))
        }
        return api.post(`/tuning/sessions/${id}/apply-best`, { profile_id: profileId })
    },
    recoverSessions: () => api.post('/tuning/sessions/recover'),
}

// Tuning SSE connection - uses EventSource for Server-Sent Events
export const createTuningSSE = (sessionId, callbacks = {}) => {
    let eventSource = null
    let reconnectTimer = null
    let lastEventId = null
    let isConnected = false
    let isManualClose = false
    const maxReconnectAttempts = 10
    let reconnectAttempts = 0
    const reconnectDelay = 1000

    const connect = () => {
        // Notify that we are attempting to connect
        if (callbacks.onConnecting) {
            callbacks.onConnecting()
        }

        const url = `/api/tuning/stream/${sessionId}` + (lastEventId ? `?since_event_id=${encodeURIComponent(lastEventId)}` : '')

        eventSource = new EventSource(url)

        eventSource.onopen = () => {
            console.log('[Tuning SSE] Connected, session:', sessionId)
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

                // Route to appropriate callback based on event type
                const payload = data.payload || {}
                const eventType = data.type

                switch (eventType) {
                    case 'init':
                        if (callbacks.onOpen) {
                            callbacks.onOpen(payload)
                        }
                        break
                    case 'progress':
                    case 'tuning_progress':
                        if (callbacks.onProgress) {
                            callbacks.onProgress(payload)
                        }
                        break
                    case 'backtest_complete':
                    case 'tuning_backtest_complete':
                        if (callbacks.onBacktestComplete) {
                            callbacks.onBacktestComplete(payload)
                        }
                        break
                    case 'backtest_start':
                    case 'tuning_backtest_start':
                        if (callbacks.onBacktestStart) {
                            callbacks.onBacktestStart(payload)
                        }
                        break
                    case 'round_complete':
                    case 'tuning_round_complete':
                        if (callbacks.onRoundComplete) {
                            callbacks.onRoundComplete(payload)
                        }
                        break
                    case 'judging':
                    case 'tuning_judging':
                        if (callbacks.onJudging) {
                            callbacks.onJudging(payload)
                        }
                        break
                    case 'judging_case_start':
                    case 'tuning_judging_case_start':
                        if (callbacks.onJudgingCaseStart) {
                            callbacks.onJudgingCaseStart(payload)
                        }
                        break
                    case 'judging_case_result':
                    case 'tuning_judging_case_result':
                        if (callbacks.onJudgingCaseResult) {
                            callbacks.onJudgingCaseResult(payload)
                        }
                        break
                    case 'judging_final':
                    case 'tuning_judging_final':
                        if (callbacks.onJudgingFinal) {
                            callbacks.onJudgingFinal(payload)
                        }
                        break
                    case 'judge_result':
                    case 'tuning_judge_result':
                        if (callbacks.onJudgeResult) {
                            callbacks.onJudgeResult(payload)
                        }
                        break
                    case 'judge_tool_call':
                    case 'tuning_judge_tool_call':
                        if (callbacks.onJudgeToolCall) {
                            callbacks.onJudgeToolCall(payload)
                        }
                        break
                    case 'judge_tool_intent':
                    case 'tuning_judge_tool_intent':
                        if (callbacks.onJudgeToolIntent) {
                            callbacks.onJudgeToolIntent(payload)
                        }
                        break
                    case 'judge_tool_calls_complete':
                    case 'tuning_judge_tool_calls_complete':
                        if (callbacks.onJudgeToolCallsComplete) {
                            callbacks.onJudgeToolCallsComplete(payload)
                        }
                        break
                    case 'completed':
                    case 'tuning_completed':
                        if (callbacks.onComplete) {
                            callbacks.onComplete(payload)
                        }
                        break
                    case 'cancelled':
                    case 'tuning_cancelled':
                        if (callbacks.onCancelled) {
                            callbacks.onCancelled(payload)
                        }
                        break
                    case 'error':
                        if (callbacks.onError) {
                            callbacks.onError(new Error(payload.message || 'Tuning error'))
                        }
                        break
                    default:
                        if (callbacks.onMessage) {
                            callbacks.onMessage(data)
                        }
                }
            } catch (e) {
                console.error('[Tuning SSE] Failed to parse message:', e)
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
                console.error('[Tuning SSE] Failed to parse completed:', e)
            }
        })

        eventSource.addEventListener('error', (event) => {
            console.error('[Tuning SSE] Error event:', event)
            if (callbacks.onError) {
                callbacks.onError(new Error('SSE connection error'))
            }
        })

        eventSource.onerror = (error) => {
            console.error('[Tuning SSE] Connection error:', error)
            isConnected = false

            if (callbacks.onClose) {
                callbacks.onClose({ code: -1, reason: 'SSE error' })
            }

            // Auto-reconnect unless manually closed
            if (!isManualClose && reconnectAttempts < maxReconnectAttempts) {
                reconnectAttempts++
                console.log(`[Tuning SSE] Reconnecting (${reconnectAttempts}/${maxReconnectAttempts})...`)
                if (callbacks.onReconnecting) {
                    callbacks.onReconnecting(reconnectAttempts, maxReconnectAttempts)
                }
                reconnectTimer = setTimeout(connect, reconnectDelay * reconnectAttempts)
            } else if (!isManualClose && reconnectAttempts >= maxReconnectAttempts) {
                // Max reconnect attempts reached, notify the callback
                if (callbacks.onMaxReconnectAttemptsReached) {
                    callbacks.onMaxReconnectAttemptsReached(maxReconnectAttempts)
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
    }

    // Start connection
    connect()

    return {
        close,
        disconnect: close, // backward compatibility for legacy callers
        getLastEventId: () => lastEventId,
        isConnected: () => isConnected
    }
}

export default api
