/**
 * Event Normalizer - 事件标准化器
 *
 * 功能:
 * - 将 SSE 事件转换为统一的页面事件格式
 * - 处理不同 domain 的事件映射
 * - 批量渲染优化
 */

/**
 * 标准化事件格式
 */
export class NormalizedEvent {
  constructor(options) {
    this.id = options.id  // event_id (session_id:sequence)
    this.type = options.type  // 事件类型
    this.domain = options.domain  // 事件域 (training/backtest/...)
    this.sessionId = options.sessionId  // 会话 ID
    this.timestamp = options.timestamp  // 时间戳（毫秒）
    this.payload = options.payload  // 事件负载数据
  }
}

/**
 * 事件标准化器
 */
export class EventNormalizer {
  /**
   * @param {Object} options
   * @param {string} options.domain - 事件域 (training/backtest/validation/portfolio/tuning)
   * @param {Object} options.callbacks - 回调函数
   * @param {Function} options.callbacks.onProgress - 进度更新
   * @param {Function} options.callbacks.onComplete - 完成
   * @param {Function} options.callbacks.onError - 错误
   * @param {Function} options.callbacks.onMetricsUpdate - 指标更新
   * @param {Function} options.callbacks.onStepAction - 步骤动作（回测）
   * @param {Function} options.callbacks.onRoundDetail - 轮次详情（调优）
   * @param {Function} options.callbacks.onRoundComplete - 轮次完成（调优）
   * @param {Function} options.callbacks.onJudging - 评判中（调优）
   * @param {Function} options.callbacks.onJudgeResult - 评判结果（调优）
   * @param {number} options.batchSize - 批量处理大小，默认 10
   * @param {number} options.batchTimeout - 批量处理超时（毫秒），默认 100
   */
  constructor(options) {
    this.domain = options.domain
    this.callbacks = options.callbacks || {}
    this.batchSize = options.batchSize || 10
    this.batchTimeout = options.batchTimeout || 100

    // 批量缓冲
    this.batchBuffer = []
    this.batchTimer = null
  }

  /**
   * 处理 SSE 消息
   */
  processMessage(message) {
    const { id, event, data } = message

    // 解析 envelope
    if (!data || typeof data !== 'object') {
      console.warn('[EventNormalizer] Invalid data format:', data)
      return
    }

    // 创建标准化事件
    const normalizedEvent = new NormalizedEvent({
      id: data.event_id || id,
      type: data.type || event,
      domain: data.domain || this.domain,
      sessionId: data.session_id,
      timestamp: data.ts || Date.now(),
      payload: data.payload || data,
    })

    // 添加到批量缓冲
    this.batchBuffer.push(normalizedEvent)

    // 检查是否应该立即处理
    if (this.batchBuffer.length >= this.batchSize) {
      this._flushBatch()
    } else {
      // 延迟处理（批量优化）
      this._scheduleBatchFlush()
    }
  }

  /**
   * 调度批量刷新
   */
  _scheduleBatchFlush() {
    if (this.batchTimer) {
      clearTimeout(this.batchTimer)
    }

    this.batchTimer = setTimeout(() => {
      this._flushBatch()
    }, this.batchTimeout)
  }

  /**
   * 刷新批量缓冲
   */
  _flushBatch() {
    if (this.batchTimer) {
      clearTimeout(this.batchTimer)
      this.batchTimer = null
    }

    if (this.batchBuffer.length === 0) {
      return
    }

    const events = [...this.batchBuffer]
    this.batchBuffer = []

    // 批量处理事件
    for (const event of events) {
      this._dispatchEvent(event)
    }
  }

  /**
   * 分发事件到对应的回调
   */
  _dispatchEvent(event) {
    const { type, domain, payload, sessionId, timestamp } = event

    // 忽略心跳事件
    if (type === 'heartbeat') {
      return
    }

    // 根据事件类型分发
    switch (type) {
      // 通用事件
      case 'started':
        this.callbacks.onProgress?.({
          ...payload,
          status: 'started',
          sessionId,
          timestamp,
        })
        break

      case 'progress':
        this.callbacks.onProgress?.({
          ...payload,
          sessionId,
          timestamp,
        })
        break

      case 'completed':
      case 'session_ended':
        this.callbacks.onComplete?.({
          ...payload,
          sessionId,
          timestamp,
        })
        break

      case 'error':
        this.callbacks.onError?.({
          ...payload,
          sessionId,
          timestamp,
        })
        break

      // 训练相关
      case 'episode_start':
      case 'episode_end':
      case 'metrics_update':
        this.callbacks.onMetricsUpdate?.({
          ...payload,
          type,
          sessionId,
          timestamp,
        })
        break

      // 回测相关
      case 'step_action':
      case 'step_result':
        this.callbacks.onStepAction?.({
          ...payload,
          type,
          sessionId,
          timestamp,
        })
        break

      // LLM 相关
      case 'llm_reasoning':
      case 'llm_decision':
        this.callbacks.onStepAction?.({
          ...payload,
          type,
          sessionId,
          timestamp,
        })
        break

      // Prompt Tuning 相关
      case 'tuning_init':
        this.callbacks.onProgress?.({
          ...payload,
          status: 'init',
          sessionId,
          timestamp,
        })
        break

      case 'tuning_progress':
        this.callbacks.onProgress?.({
          ...payload,
          sessionId,
          timestamp,
        })
        break

      case 'round_detail':
        this.callbacks.onRoundDetail?.({
          ...payload,
          sessionId,
          timestamp,
        })
        break

      case 'round_complete':
        this.callbacks.onRoundComplete?.({
          ...payload,
          sessionId,
          timestamp,
        })
        break

      case 'judging':
        this.callbacks.onJudging?.({
          ...payload,
          sessionId,
          timestamp,
        })
        break

      case 'judging_case_start':
        this.callbacks.onJudgingCaseStart?.({
          ...payload,
          sessionId,
          timestamp,
        })
        break

      case 'judging_case_result':
        this.callbacks.onJudgingCaseResult?.({
          ...payload,
          sessionId,
          timestamp,
        })
        break

      case 'judging_final':
        this.callbacks.onJudgingFinal?.({
          ...payload,
          sessionId,
          timestamp,
        })
        break

      case 'judge_result':
        this.callbacks.onJudgeResult?.({
          ...payload,
          sessionId,
          timestamp,
        })
        break

      case 'tuning_backtest_complete':
      case 'backtest_complete':
        this.callbacks.onBacktestComplete?.({
          ...payload,
          sessionId,
          timestamp,
        })
        break

      default:
        // 未知事件类型，传递给通用进度回调
        console.log('[EventNormalizer] Unknown event type:', type, 'domain:', domain)
        this.callbacks.onProgress?.({
          ...payload,
          type,
          sessionId,
          timestamp,
        })
    }
  }

  /**
   * 清空缓冲
   */
  flush() {
    this._flushBatch()
  }

  /**
   * 重置
   */
  reset() {
    this._flushBatch()
    this.batchBuffer = []
    if (this.batchTimer) {
      clearTimeout(this.batchTimer)
      this.batchTimer = null
    }
  }
}

export default EventNormalizer
