const toFiniteNumber = value => {
  const num = Number(value)
  return Number.isFinite(num) ? num : null
}

const clampProbability = value => {
  const num = toFiniteNumber(value)
  if (num === null) return null
  return Math.min(1 - 1e-6, Math.max(1e-6, num))
}

const logit = probability => Math.log(probability / (1 - probability))

export const RETURN_PRED_DIRECTION_THRESHOLD = 0.25
export const RETURN_PRED_DIRECTION_TEMPERATURE = 2
export const RETURN_PRED_EVENT_TRICLASS_SCORE_THRESHOLD = 0.8
export const RETURN_PRED_EVENT_TRICLASS_PROBABILITY_THRESHOLD = 0.9

const normalizeTargetMode = targetMode => String(targetMode || '').toLowerCase()
const isEventTriClassMode = targetMode => (
  targetMode === 'event_triclass' ||
  targetMode === 'threshold_triclass' ||
  targetMode === 'pivot_event_triclass'
)

const computeLargeTrendBinarySignalScore = probability => {
  const value = clampProbability(probability)
  if (value === null) return null
  return value
}

export const getFirstPositiveHorizonIndex = horizons => (
  Array.isArray(horizons) ? horizons.findIndex(h => Number(h) > 0) : -1
)

export const getFirstNegativeHorizonIndex = horizons => (
  Array.isArray(horizons) ? horizons.findIndex(h => Number(h) < 0) : -1
)

export const computeReturnPredictionDirectionScore = (
  directionValue,
  downProbability,
  temperature = RETURN_PRED_DIRECTION_TEMPERATURE
) => {
  if (downProbability === undefined || downProbability === null) {
    const value = toFiniteNumber(directionValue)
    if (value === null) return null
    return Math.max(-1, Math.min(1, value))
  }

  const upProbability = directionValue
  const up = clampProbability(upProbability)
  const down = clampProbability(downProbability)
  if (up === null && down === null) return null

  const safeUp = up ?? 0.5
  const safeDown = down ?? 0.5
  const safeTemperature = Math.max(1e-6, Number(temperature) || RETURN_PRED_DIRECTION_TEMPERATURE)
  return Math.tanh((logit(safeUp) - logit(safeDown)) / safeTemperature)
}

export const buildReturnPredictionDirectionOverlay = ({
  steps,
  dates,
  priceReturns,
  horizons,
  targetMode,
  threshold = RETURN_PRED_DIRECTION_THRESHOLD,
  temperature = RETURN_PRED_DIRECTION_TEMPERATURE
}) => {
  const safeSteps = Array.isArray(steps) ? steps : []
  const safeDates = Array.isArray(dates) ? dates : []
  const safePriceReturns = Array.isArray(priceReturns) ? priceReturns : []
  const safeHorizons = Array.isArray(horizons) ? horizons.map(h => Number(h)) : []
  const upIndex = getFirstPositiveHorizonIndex(safeHorizons)
  const downIndex = getFirstNegativeHorizonIndex(safeHorizons)
  const normalizedTargetMode = normalizeTargetMode(targetMode)
  const useEventTriClass = isEventTriClassMode(normalizedTargetMode)
  const useLargeTrendBinary = normalizedTargetMode === 'large_trend_binary'
  const supportsBearishSignal = !useLargeTrendBinary
  const requestedThreshold = Math.max(0, Math.min(1, Number(threshold) || RETURN_PRED_DIRECTION_THRESHOLD))
  const triggerThreshold = useEventTriClass
    ? Math.max(requestedThreshold, RETURN_PRED_EVENT_TRICLASS_SCORE_THRESHOLD)
    : requestedThreshold

  const points = []
  const scoreByDecisionIndex = new Map()
  const bullishPriceLine = Array(safeSteps.length).fill(null)
  const bearishPriceLine = Array(safeSteps.length).fill(null)
  const directionScoreLine = Array(safeSteps.length).fill(null)
  const bullishScoreLine = Array(safeSteps.length).fill(null)
  const bearishScoreLine = Array(safeSteps.length).fill(null)
  const neutralScoreLine = Array(safeSteps.length).fill(null)
  const bullishPriceMarkers = []
  const bearishPriceMarkers = []

  const pushPriceMarker = (list, point, priceReturn) => {
    if (priceReturn === undefined || priceReturn === null) return
    const value = toFiniteNumber(priceReturn)
    if (value === null) return
    list.push({
      index: point.index,
      date: point.date,
      value,
      score: point.score,
      signalType: point.signalType,
      upProbability: point.upProbability ?? null,
      downProbability: point.downProbability ?? null,
      neutralProbability: point.neutralProbability ?? null,
      targetMode: point.targetMode
    })
  }

  const paintPriceSegment = (line, decisionIndex) => {
    const currentValue = toFiniteNumber(safePriceReturns[decisionIndex])
    if (currentValue === null) return

    line[decisionIndex] = currentValue

    const nextIndex = decisionIndex + 1
    if (nextIndex >= safePriceReturns.length) return

    const nextValue = toFiniteNumber(safePriceReturns[nextIndex])
    if (nextValue !== null) {
      line[nextIndex] = nextValue
    }
  }

  if (!useEventTriClass && upIndex < 0 && downIndex < 0) {
    return {
      upIndex,
      downIndex,
      threshold: triggerThreshold,
      points,
      scoreByDecisionIndex,
      bullishPriceLine,
      bearishPriceLine,
      bullishPriceMarkers,
      bearishPriceMarkers,
      directionScoreLine,
      bullishScoreLine,
      bearishScoreLine,
      neutralScoreLine,
      predictedScatterData: [],
      actualScatterData: []
    }
  }

  safeSteps.forEach((step, decisionIndex) => {
    if (!Array.isArray(step?.return_pred)) return

    const masks = Array.isArray(step.return_masks) ? step.return_masks : []
    if (useEventTriClass) {
      if (step.return_pred.length < 3) return
      const rawDown = toFiniteNumber(step.return_pred[0])
      const rawNeutral = toFiniteNumber(step.return_pred[1])
      const rawUp = toFiniteNumber(step.return_pred[2])
      if (rawDown === null || rawNeutral === null || rawUp === null) return
      const downMask = masks[0] !== undefined ? toFiniteNumber(masks[0]) : 1
      const neutralMask = masks[1] !== undefined ? toFiniteNumber(masks[1]) : 1
      const upMask = masks[2] !== undefined ? toFiniteNumber(masks[2]) : 1
      if ((downMask ?? 0) <= 0 && (neutralMask ?? 0) <= 0 && (upMask ?? 0) <= 0) return

      const clipped = [rawDown, rawNeutral, rawUp].map(v => Math.max(0, Math.min(1, v)))
      const probSum = clipped.reduce((acc, v) => acc + v, 0)
      if (probSum <= 0) return
      const downProbability = clipped[0] / probSum
      const neutralProbability = clipped[1] / probSum
      const upProbability = clipped[2] / probSum
      const score = upProbability - downProbability
      const maxProbability = Math.max(downProbability, neutralProbability, upProbability)
      const bullishEvent = (
        upProbability === maxProbability &&
        upProbability >= RETURN_PRED_EVENT_TRICLASS_PROBABILITY_THRESHOLD &&
        score >= triggerThreshold
      )
      const bearishEvent = (
        downProbability === maxProbability &&
        downProbability >= RETURN_PRED_EVENT_TRICLASS_PROBABILITY_THRESHOLD &&
        score <= -triggerThreshold
      )
      const signalType = (
        bullishEvent
          ? 'bullish'
          : (bearishEvent ? 'bearish' : 'neutral')
      )
      const date = safeDates[decisionIndex] ?? step.date
      const priceReturn = safePriceReturns[decisionIndex]
      const point = {
        index: decisionIndex,
        date,
        directionValue: score,
        upProbability,
        neutralProbability,
        downProbability,
        score,
        targetMode: normalizedTargetMode,
        supportsBearishSignal: true,
        eventProbabilityThreshold: RETURN_PRED_EVENT_TRICLASS_PROBABILITY_THRESHOLD,
        signalType
      }
      points.push(point)
      scoreByDecisionIndex.set(decisionIndex, point)
      directionScoreLine[decisionIndex] = score

      if (signalType === 'bullish') {
        bullishScoreLine[decisionIndex] = score
        paintPriceSegment(bullishPriceLine, decisionIndex)
        pushPriceMarker(bullishPriceMarkers, point, priceReturn)
      } else if (signalType === 'bearish') {
        bearishScoreLine[decisionIndex] = score
        paintPriceSegment(bearishPriceLine, decisionIndex)
        pushPriceMarker(bearishPriceMarkers, point, priceReturn)
      } else {
        neutralScoreLine[decisionIndex] = score
      }
      return
    }

    const scalarMask = masks[0] !== undefined ? toFiniteNumber(masks[0]) : 1
    const useScalarDirection = step.return_pred.length === 1
    if (useScalarDirection) {
      if (scalarMask === null || scalarMask <= 0) return
      const upProbability = useLargeTrendBinary ? toFiniteNumber(step.return_pred[0]) : null
      const directionValue = useLargeTrendBinary
        ? computeLargeTrendBinarySignalScore(step.return_pred[0])
        : computeReturnPredictionDirectionScore(step.return_pred[0])
      if (directionValue === null) return

      const date = safeDates[decisionIndex] ?? step.date
      const priceReturn = safePriceReturns[decisionIndex]
      const point = {
        index: decisionIndex,
        date,
        directionValue,
        upProbability,
        downProbability: null,
        score: directionValue,
        targetMode: normalizedTargetMode || 'direction_value',
        supportsBearishSignal,
        signalType: directionValue >= triggerThreshold
          ? 'bullish'
          : (supportsBearishSignal && directionValue <= -triggerThreshold ? 'bearish' : 'neutral')
      }
      points.push(point)
      scoreByDecisionIndex.set(decisionIndex, point)
      directionScoreLine[decisionIndex] = directionValue

      if (point.signalType === 'bullish') {
        bullishScoreLine[decisionIndex] = directionValue
        paintPriceSegment(bullishPriceLine, decisionIndex)
        pushPriceMarker(bullishPriceMarkers, point, priceReturn)
      } else if (point.signalType === 'bearish') {
        bearishScoreLine[decisionIndex] = directionValue
        paintPriceSegment(bearishPriceLine, decisionIndex)
        pushPriceMarker(bearishPriceMarkers, point, priceReturn)
      } else {
        neutralScoreLine[decisionIndex] = directionValue
      }
      return
    }

    const upMask = upIndex >= 0 && masks[upIndex] !== undefined ? toFiniteNumber(masks[upIndex]) : 1
    const downMask = downIndex >= 0 && masks[downIndex] !== undefined ? toFiniteNumber(masks[downIndex]) : 1
    const upValid = upIndex >= 0 && upMask !== null && upMask > 0
    const downValid = downIndex >= 0 && downMask !== null && downMask > 0
    if (!upValid && !downValid) return

    const upProbability = upValid ? toFiniteNumber(step.return_pred[upIndex]) : null
    const downProbability = downValid ? toFiniteNumber(step.return_pred[downIndex]) : null
    const score = computeReturnPredictionDirectionScore(upProbability, downProbability, temperature)
    if (score === null) return

    const date = safeDates[decisionIndex] ?? step.date
    const priceReturn = safePriceReturns[decisionIndex]
    const point = {
      index: decisionIndex,
      date,
      upProbability,
      downProbability,
      score,
      supportsBearishSignal: true,
      signalType: score >= triggerThreshold
        ? 'bullish'
        : (score <= -triggerThreshold ? 'bearish' : 'neutral')
    }
    points.push(point)
    scoreByDecisionIndex.set(decisionIndex, point)
    directionScoreLine[decisionIndex] = score

    if (point.signalType === 'bullish') {
      bullishScoreLine[decisionIndex] = score
      paintPriceSegment(bullishPriceLine, decisionIndex)
      pushPriceMarker(bullishPriceMarkers, point, priceReturn)
    } else if (point.signalType === 'bearish') {
      bearishScoreLine[decisionIndex] = score
      paintPriceSegment(bearishPriceLine, decisionIndex)
      pushPriceMarker(bearishPriceMarkers, point, priceReturn)
    } else {
      neutralScoreLine[decisionIndex] = score
    }
  })

  return {
    upIndex,
    downIndex,
    threshold: triggerThreshold,
    points,
    scoreByDecisionIndex,
    bullishPriceLine,
    bearishPriceLine,
    bullishPriceMarkers,
    bearishPriceMarkers,
    directionScoreLine,
    bullishScoreLine,
    bearishScoreLine,
    neutralScoreLine,
    predictedScatterData: [],
    actualScatterData: []
  }
}
