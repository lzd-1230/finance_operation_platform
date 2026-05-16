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
  threshold = RETURN_PRED_DIRECTION_THRESHOLD,
  temperature = RETURN_PRED_DIRECTION_TEMPERATURE
}) => {
  const safeSteps = Array.isArray(steps) ? steps : []
  const safeDates = Array.isArray(dates) ? dates : []
  const safePriceReturns = Array.isArray(priceReturns) ? priceReturns : []
  const safeHorizons = Array.isArray(horizons) ? horizons.map(h => Number(h)) : []
  const upIndex = getFirstPositiveHorizonIndex(safeHorizons)
  const downIndex = getFirstNegativeHorizonIndex(safeHorizons)
  const triggerThreshold = Math.max(0, Math.min(1, Number(threshold) || RETURN_PRED_DIRECTION_THRESHOLD))

  const points = []
  const scoreByDecisionIndex = new Map()
  const bullishPriceLine = Array(safeSteps.length).fill(null)
  const bearishPriceLine = Array(safeSteps.length).fill(null)
  const directionScoreLine = Array(safeSteps.length).fill(null)
  const bullishScoreLine = Array(safeSteps.length).fill(null)
  const bearishScoreLine = Array(safeSteps.length).fill(null)
  const neutralScoreLine = Array(safeSteps.length).fill(null)

  if (upIndex < 0 && downIndex < 0) {
    return {
      upIndex,
      downIndex,
      threshold: triggerThreshold,
      points,
      scoreByDecisionIndex,
      bullishPriceLine,
      bearishPriceLine,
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
    const scalarMask = masks[0] !== undefined ? toFiniteNumber(masks[0]) : 1
    const useScalarDirection = step.return_pred.length === 1
    if (useScalarDirection) {
      if (scalarMask === null || scalarMask <= 0) return
      const directionValue = computeReturnPredictionDirectionScore(step.return_pred[0])
      if (directionValue === null) return

      const date = safeDates[decisionIndex] ?? step.date
      const priceReturn = safePriceReturns[decisionIndex]
      const point = {
        index: decisionIndex,
        date,
        directionValue,
        upProbability: null,
        downProbability: null,
        score: directionValue
      }
      points.push(point)
      scoreByDecisionIndex.set(decisionIndex, point)
      directionScoreLine[decisionIndex] = directionValue

      if (directionValue >= triggerThreshold) {
        bullishScoreLine[decisionIndex] = directionValue
        if (priceReturn !== undefined) bullishPriceLine[decisionIndex] = priceReturn
      } else if (directionValue <= -triggerThreshold) {
        bearishScoreLine[decisionIndex] = directionValue
        if (priceReturn !== undefined) bearishPriceLine[decisionIndex] = priceReturn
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
      score
    }
    points.push(point)
    scoreByDecisionIndex.set(decisionIndex, point)
    directionScoreLine[decisionIndex] = score

    if (score >= triggerThreshold) {
      bullishScoreLine[decisionIndex] = score
      if (priceReturn !== undefined) bullishPriceLine[decisionIndex] = priceReturn
    } else if (score <= -triggerThreshold) {
      bearishScoreLine[decisionIndex] = score
      if (priceReturn !== undefined) bearishPriceLine[decisionIndex] = priceReturn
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
    directionScoreLine,
    bullishScoreLine,
    bearishScoreLine,
    neutralScoreLine,
    predictedScatterData: [],
    actualScatterData: []
  }
}
