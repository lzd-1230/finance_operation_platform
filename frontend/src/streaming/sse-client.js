/**
 * SSE Client - 统一的服务器发送事件客户端
 *
 * 功能:
 * - 基于 Fetch + ReadableStream 的 SSE 实现
 * - 自动重连（指数退避）
 * - 支持粘包/拆包处理
 * - 45秒无消息自动判定 stale 并重连
 * - Last-Event-ID 续传支持
 * - 心跳检测
 */

export class SSEClient {
  /**
   * @param {Object} options
   * @param {string} options.url - SSE endpoint URL
   * @param {Object} options.callbacks - 回调函数
   * @param {Function} options.callbacks.onMessage - 接收到消息时调用
   * @param {Function} options.callbacks.onError - 发生错误时调用
   * @param {Function} options.callbacks.onOpen - 连接建立时调用
   * @param {Function} options.callbacks.onClose - 连接关闭时调用
   * @param {Function} options.callbacks.onReconnecting - 重连时调用
   * @param {Function} options.callbacks.onStale - 检测到 stale 时调用
   * @param {number} options.staleTimeout - stale 超时时间（毫秒），默认 45000
   * @param {number} options.maxReconnectAttempts - 最大重连次数，默认 10
   * @param {number} options.reconnectDelay - 基础重连延迟（毫秒），默认 1000
   * @param {string} options.lastEventId - 初始的 Last-Event-ID（用于续传）
   */
  constructor(options) {
    this.url = options.url
    this.callbacks = options.callbacks || {}

    // 重连配置
    this.reconnectAttempts = 0
    this.maxReconnectAttempts = options.maxReconnectAttempts || 10
    this.reconnectDelay = options.reconnectDelay || 1000
    this.reconnectTimer = null

    // Stale 检测
    this.staleTimeout = options.staleTimeout || 45000  // 45秒
    this.lastMessageTime = Date.now()
    this.staleCheckTimer = null

    // 连接状态
    this.isManualClose = false
    this.isConnected = false
    this.abortController = null

    // Last-Event-ID 续传
    this.lastEventId = options.lastEventId || null

    // 粘包缓冲
    this.buffer = ''
  }

  /**
   * 连接到 SSE endpoint
   */
  async connect() {
    if (this.isConnected) {
      console.log('[SSEClient] Already connected')
      return
    }

    this.isManualClose = false
    this.abortController = new AbortController()

    try {
      // 构建 URL，添加 since_event_id 参数
      const url = new URL(this.url, window.location.origin)
      if (this.lastEventId) {
        url.searchParams.set('since_event_id', this.lastEventId)
        console.log('[SSEClient] Reconnecting with Last-Event-ID:', this.lastEventId)
      }

      console.log('[SSEClient] Connecting to', url.toString())

      const response = await fetch(url.toString(), {
        method: 'GET',
        headers: {
          'Accept': 'text/event-stream',
          'Cache-Control': 'no-cache',
        },
        signal: this.abortController.signal,
      })

      if (!response.ok) {
        throw new Error(`HTTP ${response.status}: ${response.statusText}`)
      }

      this.isConnected = true
      this.reconnectAttempts = 0
      this.lastMessageTime = Date.now()

      // 启动 stale 检测
      this._startStaleDetection()

      this.callbacks.onOpen?.()

      // 读取流
      await this._readStream(response.body)

    } catch (error) {
      if (error.name === 'AbortError') {
        console.log('[SSEClient] Connection aborted')
        return
      }

      console.error('[SSEClient] Connection error:', error)
      this.callbacks.onError?.(error)

      // 尝试重连
      if (!this.isManualClose && this.reconnectAttempts < this.maxReconnectAttempts) {
        this._scheduleReconnect()
      }
    }
  }

  /**
   * 读取 ReadableStream
   */
  async _readStream(stream) {
    const reader = stream.getReader()
    const decoder = new TextDecoder('utf-8')

    try {
      // eslint-disable-next-line no-constant-condition
      while (true) {
        const { done, value } = await reader.read()

        if (done) {
          console.log('[SSEClient] Stream ended')
          break
        }

        // 解码并处理粘包
        const chunk = decoder.decode(value, { stream: true })
        this._processChunk(chunk)
      }
    } catch (error) {
      console.error('[SSEClient] Stream read error:', error)

      if (!this.isManualClose) {
        this.callbacks.onError?.(error)
        this._scheduleReconnect()
      }
    } finally {
      reader.releaseLock()
      this.isConnected = false
      this._stopStaleDetection()
      this.callbacks.onClose?.()
    }
  }

  /**
   * 处理数据块（支持粘包/拆包）
   */
  _processChunk(chunk) {
    // 追加到缓冲区
    this.buffer += chunk

    // 按双换行符分割事件
    const events = this.buffer.split('\n\n')

    // 最后一个可能是不完整的，保留在缓冲区
    this.buffer = events.pop() || ''

    // 处理完整的事件
    for (const eventText of events) {
      if (eventText.trim()) {
        this._processEvent(eventText)
      }
    }
  }

  /**
   * 处理单个 SSE 事件
   */
  _processEvent(eventText) {
    this.lastMessageTime = Date.now()

    const lines = eventText.split('\n')
    let eventId = null
    let eventType = 'message'
    let data = ''

    for (const line of lines) {
      if (line.startsWith('id:')) {
        eventId = line.substring(3).trim()
      } else if (line.startsWith('event:')) {
        eventType = line.substring(6).trim()
      } else if (line.startsWith('data:')) {
        data += line.substring(5).trim()
      }
    }

    // 更新 Last-Event-ID
    if (eventId) {
      this.lastEventId = eventId
    }

    // 解析 data
    let payload = null
    if (data) {
      try {
        payload = JSON.parse(data)
      } catch (e) {
        console.warn('[SSEClient] Failed to parse data as JSON:', data)
        payload = { raw: data }
      }
    }

    // 回调
    this.callbacks.onMessage?.({
      id: eventId,
      event: eventType,
      data: payload,
    })
  }

  /**
   * 启动 stale 检测
   */
  _startStaleDetection() {
    this._stopStaleDetection()

    this.staleCheckTimer = setInterval(() => {
      const timeSinceLastMessage = Date.now() - this.lastMessageTime

      if (timeSinceLastMessage > this.staleTimeout) {
        console.log(`[SSEClient] Stale connection detected: ${timeSinceLastMessage}ms without message`)
        this.callbacks.onStale?.(timeSinceLastMessage)

        // 自动重连
        this._reconnectDueToStale()
      }
    }, 5000)  // 每 5 秒检查一次
  }

  /**
   * 停止 stale 检测
   */
  _stopStaleDetection() {
    if (this.staleCheckTimer) {
      clearInterval(this.staleCheckTimer)
      this.staleCheckTimer = null
    }
  }

  /**
   * 因 stale 而重连
   */
  _reconnectDueToStale() {
    console.log('[SSEClient] Reconnecting due to stale connection')

    // 中断当前连接
    if (this.abortController) {
      this.abortController.abort()
    }

    // 重置状态
    this.isConnected = false
    this.reconnectAttempts = 0  // stale 重连不计数

    // 立即重连
    this.connect()
  }

  /**
   * 调度重连（指数退避）
   */
  _scheduleReconnect() {
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer)
    }

    // 指数退避：1s, 2s, 4s, 8s, ... 最大 30s
    const delay = Math.min(
      this.reconnectDelay * Math.pow(2, this.reconnectAttempts),
      30000
    )

    this.reconnectAttempts++

    console.log(`[SSEClient] Scheduling reconnect attempt ${this.reconnectAttempts}/${this.maxReconnectAttempts} in ${delay}ms`)

    this.callbacks.onReconnecting?.(this.reconnectAttempts, this.maxReconnectAttempts)

    this.reconnectTimer = setTimeout(() => {
      this.connect()
    }, delay)
  }

  /**
   * 关闭连接
   */
  close() {
    console.log('[SSEClient] Closing connection')

    this.isManualClose = true
    this._stopStaleDetection()

    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer)
      this.reconnectTimer = null
    }

    if (this.abortController) {
      this.abortController.abort()
      this.abortController = null
    }

    this.isConnected = false
    this.buffer = ''
  }

  /**
   * 获取当前状态
   */
  getState() {
    return {
      isConnected: this.isConnected,
      reconnectAttempts: this.reconnectAttempts,
      lastEventId: this.lastEventId,
      lastMessageTime: this.lastMessageTime,
      timeSinceLastMessage: Date.now() - this.lastMessageTime,
      isStale: (Date.now() - this.lastMessageTime) > this.staleTimeout,
    }
  }

  /**
   * 更新 Last-Event-ID（用于手动续传）
   */
  setLastEventId(eventId) {
    this.lastEventId = eventId
  }
}

export default SSEClient
