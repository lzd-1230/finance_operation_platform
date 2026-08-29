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

  it('builds predicted red and green curve segments without realization markers', () => {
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
    expect(result.bullishPriceLine[1]).toBe(4)
    expect(result.bullishPriceLine[2]).toBeNull()
    expect(result.bearishPriceLine[1]).toBeNull()
    expect(result.bearishPriceLine[2]).toBe(5)
    expect(result.bullishPriceMarkers).toEqual([
      expect.objectContaining({
        index: 0,
        date: '2026-01-01',
        value: 3,
        signalType: 'bullish'
      })
    ])
    expect(result.bearishPriceMarkers).toEqual([
      expect.objectContaining({
        index: 2,
        date: '2026-01-03',
        value: 5,
        signalType: 'bearish'
      })
    ])
    expect(result.predictedScatterData).toEqual([])
    expect(result.actualScatterData).toEqual([])
  })

  it('treats low large-trend binary probability as no large-up signal, not bearish', () => {
    const result = buildReturnPredictionDirectionOverlay({
      steps: [
        { date: '2026-01-01', return_pred: [0.8], return_masks: [1] },
        { date: '2026-01-02', return_pred: [0.5], return_masks: [1] },
        { date: '2026-01-03', return_pred: [0.1], return_masks: [1] }
      ],
      dates: ['2026-01-01', '2026-01-02', '2026-01-03'],
      priceReturns: [3, 4, 5],
      horizons: [20],
      targetMode: 'large_trend_binary',
      threshold: RETURN_PRED_DIRECTION_THRESHOLD
    })

    expect(result.points[0].score).toBeCloseTo(0.8, 8)
    expect(result.points[1].score).toBeCloseTo(0.5, 8)
    expect(result.points[2].score).toBeCloseTo(0.1, 8)
    expect(result.bullishScoreLine[0]).toBeCloseTo(0.8, 8)
    expect(result.bullishScoreLine[1]).toBeCloseTo(0.5, 8)
    expect(result.neutralScoreLine[2]).toBeCloseTo(0.1, 8)
    expect(result.bearishScoreLine.every(v => v === null)).toBe(true)
    expect(result.points[2].signalType).toBe('neutral')
  })

  it('uses event-triclass probabilities as down neutral up signals', () => {
    const result = buildReturnPredictionDirectionOverlay({
      steps: [
        { date: '2026-01-01', return_pred: [0.9, 0.05, 0.05], return_masks: [1, 1, 1] },
        { date: '2026-01-02', return_pred: [0.05, 0.9, 0.05], return_masks: [1, 1, 1] },
        { date: '2026-01-03', return_pred: [0.05, 0.05, 0.9], return_masks: [1, 1, 1] }
      ],
      dates: ['2026-01-01', '2026-01-02', '2026-01-03'],
      priceReturns: [3, 4, 5],
      horizons: [20, -20],
      targetMode: 'event_triclass',
      threshold: RETURN_PRED_DIRECTION_THRESHOLD
    })

    expect(result.points).toHaveLength(3)
    expect(result.points[0].signalType).toBe('bearish')
    expect(result.points[1].signalType).toBe('neutral')
    expect(result.points[2].signalType).toBe('bullish')
    expect(result.bearishScoreLine[0]).toBeLessThan(-RETURN_PRED_DIRECTION_THRESHOLD)
    expect(result.neutralScoreLine[1]).toBeCloseTo(0, 8)
    expect(result.bullishScoreLine[2]).toBeGreaterThan(RETURN_PRED_DIRECTION_THRESHOLD)
    expect(result.bearishPriceMarkers.map(p => p.index)).toEqual([0])
    expect(result.bullishPriceMarkers.map(p => p.index)).toEqual([2])
  })

  it('uses pivot-event-triclass probabilities as down neutral up signals', () => {
    const result = buildReturnPredictionDirectionOverlay({
      steps: [
        { date: '2026-01-01', return_pred: [0.9, 0.05, 0.05], return_masks: [1, 1, 1] },
        { date: '2026-01-02', return_pred: [0.05, 0.05, 0.9], return_masks: [1, 1, 1] }
      ],
      dates: ['2026-01-01', '2026-01-02'],
      priceReturns: [3, 4],
      horizons: [60, -60],
      targetMode: 'pivot_event_triclass',
      threshold: RETURN_PRED_DIRECTION_THRESHOLD
    })

    expect(result.points.map(p => p.signalType)).toEqual(['bearish', 'bullish'])
    expect(result.bearishPriceMarkers.map(p => p.index)).toEqual([0])
    expect(result.bullishPriceMarkers.map(p => p.index)).toEqual([1])
  })

  it('keeps moderate event-triclass bias neutral under the default high-confidence event preset', () => {
    const result = buildReturnPredictionDirectionOverlay({
      steps: [
        { date: '2026-01-01', return_pred: [0.2, 0.15, 0.65], return_masks: [1, 1, 1] },
        { date: '2026-01-02', return_pred: [0.62, 0.16, 0.22], return_masks: [1, 1, 1] }
      ],
      dates: ['2026-01-01', '2026-01-02'],
      priceReturns: [3, 4],
      horizons: [20, -20],
      targetMode: 'event_triclass',
      threshold: RETURN_PRED_DIRECTION_THRESHOLD
    })

    expect(result.points.map(p => p.signalType)).toEqual(['neutral', 'neutral'])
    expect(result.bullishPriceMarkers).toEqual([])
    expect(result.bearishPriceMarkers).toEqual([])
    expect(result.bullishPriceLine).toEqual([null, null])
    expect(result.bearishPriceLine).toEqual([null, null])
  })

  it('colors event-triclass prediction on the following price segment', () => {
    const result = buildReturnPredictionDirectionOverlay({
      steps: [
        { date: '2026-01-01', return_pred: [0.9, 0.05, 0.05], return_masks: [1, 1, 1] },
        { date: '2026-01-02', return_pred: [0.05, 0.05, 0.9], return_masks: [1, 1, 1] },
        { date: '2026-01-03', return_pred: [0.05, 0.9, 0.05], return_masks: [1, 1, 1] }
      ],
      dates: ['2026-01-01', '2026-01-02', '2026-01-03'],
      priceReturns: [3, 4, 5],
      targetMode: 'event_triclass',
      threshold: RETURN_PRED_DIRECTION_THRESHOLD
    })

    expect(result.bearishPriceLine[0]).toBe(3)
    expect(result.bearishPriceLine[1]).toBe(4)
    expect(result.bearishPriceLine[2]).toBeNull()
    expect(result.bullishPriceLine[0]).toBeNull()
    expect(result.bullishPriceLine[1]).toBe(4)
    expect(result.bullishPriceLine[2]).toBe(5)
  })
})
