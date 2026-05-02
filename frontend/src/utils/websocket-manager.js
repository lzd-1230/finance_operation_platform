/**
 * WebSocket Manager with automatic reconnection, visibility handling, and stale detection.
 *
 * Features:
 * - Automatic reconnection with exponential backoff (max 10 attempts)
 * - Page visibility change detection (buffers messages when page is hidden)
 * - Heartbeat detection (reconnects if no message received for 30s)
 * - Message buffering during background/reconnection periods
 * - Recovery data request support
 * - Cursor persistence for session recovery
 * - Stale connection detection
 */

export class WebSocketManager {
  /**
   * @param {Object} options
   * @param {string} options.url - WebSocket URL
   * @param {Object} options.callbacks - Callback functions
   * @param {Function} options.callbacks.onOpen - Called when connection opens
   * @param {Function} options.callbacks.onMessage - Called for each message (raw)
   * @param {Function} options.callbacks.onProgress - Called for progress updates
   * @param {Function} options.callbacks.onComplete - Called when backtest completes
   @param {Function} options.callbacks.onError - Called on WebSocket error
   * @param {Function} options.callbacks.onClose - Called when connection closes
   * @param {Function} options.callbacks.onReconnecting - Called when attempting reconnect
   * @param {Function} options.callbacks.onVisibilityChange - Called when page visibility changes
   * @param {Function} options.callbacks.onStale - Called when connection may be stale
   * @param {number} options.maxReconnectAttempts - Maximum reconnection attempts (default: 10)
   * @param {number} options.reconnectDelay - Base delay for reconnection in ms (default: 1000)
   * @param {number} options.heartbeatTimeout - Time without messages before reconnect in ms (default: 30000)
   * @param {number} options.staleTimeout - Time without messages before calling onStale (default: 60000)
   */
  constructor(options) {
    this.url = options.url
    this.callbacks = options.callbacks || {}
    this.sessionId = options.sessionId || null

    // WebSocket instance
    this.ws = null

    // Reconnection configuration
    this.reconnectAttempts = 0
    this.maxReconnectAttempts = options.maxReconnectAttempts || 10
    this.reconnectDelay = options.reconnectDelay || 1000
    this.reconnectTimer = null

    // State tracking
    this.isPageVisible = true
    this.isManualClose = false
    this.isConnected = false

    // Message buffering for background periods
    this.messageBuffer = []
    this.maxBufferSize = 500

    // Heartbeat detection
    this.lastMessageTime = Date.now()
    this.heartbeatTimeout = options.heartbeatTimeout || 30000
    this.heartbeatTimer = null

    // Stale detection
    this.staleTimeout = options.staleTimeout || 60000
    this.staleCheckTimer = null
    this.lastStaleCheckTime = Date.now()

    // Last known state for recovery
    this.lastStepId = 0
    this.lastTimestamp = 0

    // Cursor persistence
    this.cursorStorageKey = options.cursorStorageKey || 'ws_cursor_v1'

    // Bind visibility change handler
    this._handleVisibilityChange = this._handleVisibilityChange.bind(this)

    // Track if we've been initialized
    this._initialized = false
  }

  /**
   * Connect to WebSocket server
   */
  connect() {
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) {
      console.log('[WebSocketManager] Already connected or connecting')
      return
    }

    this._initialized = true
    this.isManualClose = false

    try {
      console.log(`[WebSocketManager] Connecting to ${this.url}`)
      this.ws = new WebSocket(this.url)

      this.ws.onopen = () => {
        console.log('[WebSocketManager] Connected to', this.url)
        this.isConnected = true
        this.reconnectAttempts = 0
        this.lastMessageTime = Date.now()

        // Start heartbeat monitoring
        this._startHeartbeat()

        // Start stale detection
        this._startStaleDetection()

        // Add visibility change listener
        document.addEventListener('visibilitychange', this._handleVisibilityChange)

        // Apply cursor state for recovery
        this._applyCursor()

        // Request missed data if reconnecting
        if (this.lastStepId > 0 || this.lastTimestamp > 0) {
          this._requestMissedData()
        }

        this.callbacks.onOpen?.()
      }

      this.ws.onmessage = (event) => {
        this.lastMessageTime = Date.now()
        this._resetStaleDetection()

        try {
          const data = JSON.parse(event.data)
          console.log('[WebSocketManager] Received message type:', data.type, 'session_id:', data.session_id)

          // Update tracking for recovery
          if (data.current_step !== undefined) {
            this.lastStepId = data.current_step
          }
          if (data.timestamp !== undefined) {
            this.lastTimestamp = data.timestamp
          }

          // Save cursor to localStorage for persistence
          this._saveCursor()

          // Handle different message types
          if (data.type === 'completed') {
            console.log('[WebSocketManager] Dispatching to onComplete')
            this.callbacks.onComplete?.(data)
            // Stop heartbeat on completion
            this._stopHeartbeat()
          } else if (data.type === 'keepalive') {
            // Ignore keepalive, just update lastMessageTime
            console.log('[WebSocketManager] Received keepalive')
          } else if (data.type === 'round_detail') {
            console.log('[WebSocketManager] Dispatching to onRoundDetail')
            this.callbacks.onRoundDetail?.(data)
          } else if (data.type === 'round_complete') {
            console.log('[WebSocketManager] Dispatching to onRoundComplete')
            this.callbacks.onRoundComplete?.(data)
          } else if (data.type === 'judging') {
            console.log('[WebSocketManager] Dispatching to onJudging')
            this.callbacks.onJudging?.(data)
          } else if (data.type === 'judge_result') {
            console.log('[WebSocketManager] Dispatching to onJudgeResult')
            this.callbacks.onJudgeResult?.(data)
          } else if (data.type === 'backtest_complete') {
            console.log('[WebSocketManager] Dispatching to onBacktestComplete')
            this.callbacks.onBacktestComplete?.(data)
          } else if (data.type === 'session_ended') {
            console.log('[WebSocketManager] Dispatching session_ended to onComplete')
            this.callbacks.onComplete?.(data)
            this._stopHeartbeat()
          } else if (data.type === 'progress' || data.type === 'init' || data.type === 'status') {
            console.log('[WebSocketManager] Dispatching to onProgress, isPageVisible:', this.isPageVisible)
            // For 'init' messages, flatten session data into the message for consistent handling
            let processedData = data
            if (data.type === 'init' && data.session) {
              processedData = {
                ...data,
                status: data.session.status,
                round: data.session.current_round,
                total_rounds: data.session.config?.max_rounds ?? 0,
                progress_detail: data.session.progress_detail,
                detail: data.session.progress_detail,
                overall_progress_percent: data.session.overall_progress_percent,
                percent: data.session.overall_progress_percent,
              }
            }
            // Buffer messages when page is hidden
            if (!this.isPageVisible) {
              this._bufferMessage(processedData)
            } else {
              this.callbacks.onProgress?.(processedData)
            }
          } else {
            console.log('[WebSocketManager] Unknown message type, dispatching to onProgress:', data.type)
            // Buffer messages when page is hidden
            if (!this.isPageVisible) {
              this._bufferMessage(data)
            } else {
              this.callbacks.onProgress?.(data)
            }
          }

          // Also call raw onMessage if defined
          this.callbacks.onMessage?.(data)

        } catch (e) {
          console.error('[WebSocketManager] Failed to parse message:', e)
        }
      }

      this.ws.onerror = (error) => {
        console.error('[WebSocketManager] WebSocket error:', error)
        this.callbacks.onError?.(error)
      }

      this.ws.onclose = (event) => {
        console.log(`[WebSocketManager] Connection closed: code=${event.code}, reason=${event.reason}`)
        this.isConnected = false
        this._stopHeartbeat()
        this._stopStaleDetection()

        // Remove visibility listener
        document.removeEventListener('visibilitychange', this._handleVisibilityChange)

        this.callbacks.onClose?.(event)

        // Attempt reconnection if not manually closed
        if (!this.isManualClose && this.reconnectAttempts < this.maxReconnectAttempts) {
          this._scheduleReconnect()
        }
      }

    } catch (e) {
      console.error('[WebSocketManager] Failed to create WebSocket:', e)
      this._scheduleReconnect()
    }
  }

  /**
   * Handle page visibility changes
   */
  _handleVisibilityChange() {
    const wasVisible = this.isPageVisible
    this.isPageVisible = !document.hidden

    console.log(`[WebSocketManager] Visibility changed: ${wasVisible} -> ${this.isPageVisible}`)

    this.callbacks.onVisibilityChange?.(this.isPageVisible)

    if (this.isPageVisible && !wasVisible) {
      // Page became visible

      // Flush buffered messages
      this._flushBuffer()

      // Check if we need to reconnect
      if (!this.isConnected && !this.isManualClose) {
        console.log('[WebSocketManager] Page visible, reconnecting...')
        this.reconnectAttempts = 0 // Reset attempts when user returns
        this.connect()
      } else if (this.isConnected) {
        // Request any data we might have missed
        this._requestMissedData()
      }
    }
  }

  /**
   * Buffer a message for later processing
   */
  _bufferMessage(data) {
    this.messageBuffer.push({
      data,
      timestamp: Date.now()
    })

    // Limit buffer size
    if (this.messageBuffer.length > this.maxBufferSize) {
      this.messageBuffer = this.messageBuffer.slice(-this.maxBufferSize)
    }
  }

  /**
   * Flush buffered messages to callback
   */
  _flushBuffer() {
    if (this.messageBuffer.length === 0) return

    console.log(`[WebSocketManager] Flushing ${this.messageBuffer.length} buffered messages`)

    // Process buffered messages in order
    for (const item of this.messageBuffer) {
      this.callbacks.onProgress?.(item.data)
    }

    this.messageBuffer = []
  }

  /**
   * Request missed data from server after reconnection
   */
  _requestMissedData() {
    if (!this.isConnected || !this.ws) return

    // Send recovery request to server
    try {
      this.ws.send(JSON.stringify({
        type: 'recovery_request',
        since_step: this.lastStepId,
        since_timestamp: this.lastTimestamp
      }))
      console.log(`[WebSocketManager] Requested missed data since step ${this.lastStepId}`)
    } catch (e) {
      console.error('[WebSocketManager] Failed to request missed data:', e)
    }
  }

  /**
   * Schedule a reconnection attempt with exponential backoff
   */
  _scheduleReconnect() {
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer)
    }

    // Exponential backoff: 1s, 2s, 4s, 8s, ... up to 30s
    const delay = Math.min(
      this.reconnectDelay * Math.pow(2, this.reconnectAttempts),
      30000
    )

    this.reconnectAttempts++

    console.log(`[WebSocketManager] Scheduling reconnect attempt ${this.reconnectAttempts}/${this.maxReconnectAttempts} in ${delay}ms`)

    this.callbacks.onReconnecting?.(this.reconnectAttempts, this.maxReconnectAttempts)

    this.reconnectTimer = setTimeout(() => {
      this.connect()
    }, delay)
  }

  /**
   * Start heartbeat monitoring
   */
  _startHeartbeat() {
    this._stopHeartbeat()

    this.heartbeatTimer = setInterval(() => {
      const timeSinceLastMessage = Date.now() - this.lastMessageTime

      if (timeSinceLastMessage > this.heartbeatTimeout) {
        console.log(`[WebSocketManager] No message for ${timeSinceLastMessage}ms, reconnecting...`)

        // Force close and reconnect
        if (this.ws) {
          this.ws.close()
        }
      }
    }, 5000) // Check every 5 seconds
  }

  // ===== Stale Detection Methods =====

  /**
   * Start stale detection monitoring
   * Calls onStale callback when no message received for staleTimeout ms
   */
  _startStaleDetection() {
    this._stopStaleDetection()
    this.lastStaleCheckTime = Date.now()

    this.staleCheckTimer = setInterval(() => {
      const timeSinceLastMessage = Date.now() - this.lastMessageTime

      if (timeSinceLastMessage > this.staleTimeout) {
        console.log(`[WebSocketManager] Connection may be stale: ${timeSinceLastMessage}ms without message`)
        this.callbacks.onStale?.(timeSinceLastMessage)
      }
    }, 5000) // Check every 5 seconds
  }

  /**
   * Stop stale detection monitoring
   */
  _stopStaleDetection() {
    if (this.staleCheckTimer) {
      clearInterval(this.staleCheckTimer)
      this.staleCheckTimer = null
    }
  }

  /**
   * Reset stale detection timer (call when receiving any message)
   */
  _resetStaleDetection() {
    this.lastStaleCheckTime = Date.now()
  }

  // ===== Cursor Persistence Methods =====

  /**
   * Save cursor state to localStorage
   */
  _saveCursor() {
    try {
      const state = {
        sessionId: this.sessionId,
        stepId: this.lastStepId,
        timestamp: this.lastTimestamp,
        savedAt: Date.now()
      }
      localStorage.setItem(this.cursorStorageKey, JSON.stringify(state))
      console.log('[WebSocketManager] Cursor saved:', state)
    } catch (e) {
      console.error('[WebSocketManager] Failed to save cursor:', e)
    }
  }

  /**
   * Load cursor state from localStorage
   * @returns {Object|null} Cursor state or null if not found/expired
   */
  _loadCursor() {
    try {
      const raw = localStorage.getItem(this.cursorStorageKey)
      if (!raw) return null

      const state = JSON.parse(raw)
      // Check if cursor is still valid (within 24 hours)
      if (Date.now() - state.savedAt > 24 * 60 * 60 * 1000) {
        localStorage.removeItem(this.cursorStorageKey)
        console.log('[WebSocketManager] Cursor expired, cleared')
        return null
      }

      // Check if cursor belongs to current session
      if (state.sessionId !== this.sessionId) {
        console.log('[WebSocketManager] Cursor session mismatch:', { expected: this.sessionId, found: state.sessionId })
        return null
      }

      console.log('[WebSocketManager] Cursor loaded:', state)
      return state
    } catch (e) {
      console.error('[WebSocketManager] Failed to load cursor:', e)
      return null
    }
  }

  /**
   * Clear cursor state from localStorage
   */
  _clearCursor() {
    localStorage.removeItem(this.cursorStorageKey)
    console.log('[WebSocketManager] Cursor cleared')
  }

  /**
   * Apply loaded cursor to current connection state
   * @returns {boolean} True if cursor was applied
   */
  _applyCursor() {
    const cursor = this._loadCursor()
    if (cursor) {
      this.lastStepId = cursor.stepId || 0
      this.lastTimestamp = cursor.timestamp || 0
      console.log('[WebSocketManager] Cursor applied:', { stepId: this.lastStepId, timestamp: this.lastTimestamp })
      return true
    }
    return false
  }

  /**
   * Stop heartbeat monitoring
   */
  _stopHeartbeat() {
    if (this.heartbeatTimer) {
      clearInterval(this.heartbeatTimer)
      this.heartbeatTimer = null
    }
  }

  /**
   * Send a message through the WebSocket
   * @param {Object} data - Data to send (will be JSON stringified)
   */
  send(data) {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(data))
      return true
    }
    return false
  }

  /**
   * Get current connection state
   */
  getState() {
    return {
      isConnected: this.isConnected,
      isPageVisible: this.isPageVisible,
      reconnectAttempts: this.reconnectAttempts,
      lastStepId: this.lastStepId,
      lastTimestamp: this.lastTimestamp,
      bufferSize: this.messageBuffer.length,
      timeSinceLastMessage: Date.now() - this.lastMessageTime,
      isStale: (Date.now() - this.lastMessageTime) > this.staleTimeout
    }
  }

  /**
   * Close the WebSocket connection
   */
  close() {
    console.log('[WebSocketManager] Closing connection')

    this.isManualClose = true
    this._stopHeartbeat()
    this._stopStaleDetection()

    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer)
      this.reconnectTimer = null
    }

    document.removeEventListener('visibilitychange', this._handleVisibilityChange)

    if (this.ws) {
      this.ws.close()
      this.ws = null
    }

    this.isConnected = false
    this.messageBuffer = []

    // Clear cursor on manual close (session is done)
    this._clearCursor()
  }

  /**
   * Alias for close() - for compatibility with existing code
   */
  disconnect() {
    this.close()
  }

  /**
   * Check if the manager has been initialized
   */
  isInitialized() {
    return this._initialized
  }
}

export default WebSocketManager
