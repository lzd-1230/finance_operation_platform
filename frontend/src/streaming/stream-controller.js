/**
 * Stream Controller - 流控制器
 *
 * 功能:
 * - 统一管理 SSE 连接和事件流
 * - 整合 SSEClient 和 EventNormalizer
 * - 提供简单的 API 给页面使用
 * - 支持多页面复用
 */

import { SSEClient } from './sse-client.js'
import { EventNormalizer } from './event-normalizer.js'

/**
 * 流控制器
 */
export class StreamController {
  /**
   * @param {Object} options
   * @param {string} options.domain - 事件域 (training/backtest/validation/portfolio/tuning)
   * @param {Object} options.callbacks - 回调函数（传递给 EventNormalizer）
   * @param {number} options.staleTimeout - stale 超时（毫秒）
   * @param {number} options.maxReconnectAttempts - 最大重连次数
   * @param {number} options.batchSize - 批量处理大小
   * @param {number} options.batchTimeout - 批量处理超时（毫秒）
   */
  constructor(options) {
    this.domain = options.domain
    this.callbacks = options.callbacks || {}
    this.staleTimeout = options.staleTimeout || 45000
    this.maxReconnectAttempts = options.maxReconnectAttempts || 10
    this.batchSize = options.batchSize || 10
    this.batchTimeout = options.batchTimeout || 100

    // 内部组件
    this.sseClient = null
    this.normalizer = null

    // 状态
    this.sessionId = null
    this.baseUrl = null
  }

  /**
   * 连接到 SSE endpoint
   *
   * @param {string} sessionId - 会话 ID
   * @param {string} endpoint - SSE endpoint (如 '/api/training/sse')
   */
  connect(sessionId, endpoint) {
    // 断开现有连接
    this.disconnect()

    this.sessionId = sessionId
    this.baseUrl = endpoint

    // 构建 URL
    const url = `${endpoint}/${sessionId}`

    // 创建 EventNormalizer
    this.normalizer = new EventNormalizer({
      domain: this.domain,
      callbacks: this.callbacks,
      batchSize: this.batchSize,
      batchTimeout: this.batchTimeout,
    })

    // 创建 SSEClient
    this.sseClient = new SSEClient({
      url,
      staleTimeout: this.staleTimeout,
      maxReconnectAttempts: this.maxReconnectAttempts,
      callbacks: {
        onMessage: (message) => {
          this.normalizer.processMessage(message)
        },
        onOpen: () => {
          console.log(`[StreamController] Connected to ${this.domain} session ${sessionId}`)
          this.callbacks.onConnected?.()
        },
        onClose: () => {
          console.log(`[StreamController] Disconnected from ${this.domain} session ${sessionId}`)
          this.callbacks.onDisconnected?.()
        },
        onError: (error) => {
          console.error(`[StreamController] Error:`, error)
          this.callbacks.onConnectionError?.(error)
        },
        onReconnecting: (attempt, maxAttempts) => {
          console.log(`[StreamController] Reconnecting (${attempt}/${maxAttempts})`)
          this.callbacks.onReconnecting?.(attempt, maxAttempts)
        },
        onStale: (timeSinceLastMessage) => {
          console.warn(`[StreamController] Stale connection: ${timeSinceLastMessage}ms`)
          this.callbacks.onStale?.(timeSinceLastMessage)
        },
      },
    })

    // 连接
    this.sseClient.connect()
  }

  /**
   * 断开连接
   */
  disconnect() {
    if (this.sseClient) {
      this.sseClient.close()
      this.sseClient = null
    }

    if (this.normalizer) {
      this.normalizer.reset()
      this.normalizer = null
    }

    this.sessionId = null
    this.baseUrl = null
  }

  /**
   * 恢复连接（使用 Last-Event-ID 续传）
   */
  resume() {
    if (!this.sessionId || !this.baseUrl) {
      console.warn('[StreamController] Cannot resume: no session to resume')
      return
    }

    const lastEventId = this.sseClient?.lastEventId

    if (lastEventId) {
      console.log('[StreamController] Resuming with Last-Event-ID:', lastEventId)
      this.connect(this.sessionId, this.baseUrl)
    } else {
      console.log('[StreamController] Resuming without Last-Event-ID')
      this.connect(this.sessionId, this.baseUrl)
    }
  }

  /**
   * 获取当前状态
   */
  getState() {
    return {
      sessionId: this.sessionId,
      isConnected: this.sseClient?.isConnected || false,
      lastEventId: this.sseClient?.lastEventId || null,
      reconnectAttempts: this.sseClient?.reconnectAttempts || 0,
      sseState: this.sseClient?.getState() || null,
    }
  }

  /**
   * 手动设置 Last-Event-ID（用于跨页面续传）
   */
  setLastEventId(eventId) {
    if (this.sseClient) {
      this.sseClient.setLastEventId(eventId)
    }
  }

  /**
   * 刷新批量缓冲
   */
  flush() {
    if (this.normalizer) {
      this.normalizer.flush()
    }
  }
}

/**
 * 创建 Training 流控制器
 */
export function createTrainingStreamController(callbacks) {
  return new StreamController({
    domain: 'training',
    callbacks,
  })
}

/**
 * 创建 Backtest 流控制器
 */
export function createBacktestStreamController(callbacks) {
  return new StreamController({
    domain: 'backtest',
    callbacks,
  })
}

/**
 * 创建 Validation 流控制器
 */
export function createValidationStreamController(callbacks) {
  return new StreamController({
    domain: 'validation',
    callbacks,
  })
}

/**
 * 创建 Portfolio 流控制器
 */
export function createPortfolioStreamController(callbacks) {
  return new StreamController({
    domain: 'portfolio',
    callbacks,
  })
}

/**
 * 创建 Tuning 流控制器
 */
export function createTuningStreamController(callbacks) {
  return new StreamController({
    domain: 'tuning',
    callbacks,
  })
}

export default StreamController
