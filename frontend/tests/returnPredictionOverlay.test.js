import { describe, expect, it } from 'vitest'
import {
  RETURN_PRED_DIRECTION_THRESHOLD,
  buildReturnPredictionDirectionOverlay,
  computeReturnPredictionDirectionScore
} from '../src/utils/returnPredictionOverlay'

describe('return prediction direction overlay', () => {
  it('uses scalar tanh direction value directly', () => {
    const bullish = computeReturnPredictionDirectionScore(0.8)
    const bearish = computeReturnPredictionDirectionScore(-0.8)
    const neutral = computeReturnPredictionDirectionScore(0.02)

    expect(bullish).toBeCloseTo(0.8, 8)
    expect(bearish).toBeCloseTo(-0.8, 8)
    expect(neutral).toBeCloseTo(0.02, 8)
  })

  it('builds decision-day red and green line segments without realization markers', () => {
    const result = buildReturnPredictionDirectionOverlay({
      steps: [
        { date: '2026-01-01', return_pred: [0.8], return_masks: [1] },
        { date: '2026-01-02', return_pred: [0.1], return_masks: [1] },
        { date: '2026-01-03', return_pred: [-0.8], return_masks: [1] }
      ],
      dates: ['2026-01-01', '2026-01-02', '2026-01-03'],
      priceReturns: [3, 4, 5],
      horizons: [20],
      threshold: RETURN_PRED_DIRECTION_THRESHOLD
    })

    expect(result.points).toHaveLength(3)
    expect(result.points[0].directionValue).toBe(0.8)
    expect(result.bullishPriceLine[0]).toBe(3)
    expect(result.bullishPriceLine[1]).toBeNull()
    expect(result.bearishPriceLine[2]).toBe(5)
    expect(result.predictedScatterData).toEqual([])
    expect(result.actualScatterData).toEqual([])
  })
})
