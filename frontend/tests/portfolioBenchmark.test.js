import { describe, expect, it } from 'vitest'
import {
  buildPortfolioBenchmarkAnalysis,
  formatWeightDeltaSummary
} from '../src/utils/portfolioBenchmark.js'

describe('portfolio benchmark analysis', () => {
  const steps = [
    {
      date: '2026-01-02',
      portfolio_value: 100000,
      benchmark_value: 100000,
      turnover: 0,
      cash_ratio: 0.2,
      weight_delta: {},
      action: 'Hold all'
    },
    {
      date: '2026-01-03',
      portfolio_value: 102000,
      benchmark_value: 101000,
      turnover: 0.35,
      cash_ratio: 0.1,
      weight_delta: { '601919': 0.2, '513130': -0.1 },
      action: 'Buy 601919, Sell 513130'
    },
    {
      date: '2026-01-04',
      portfolio_value: 101000,
      benchmark_value: 103000,
      turnover: 0.18,
      cash_ratio: 0.15,
      weight_delta: { '159915': 0.15, '601919': -0.12 },
      action: 'Buy 159915, Sell 601919'
    }
  ]

  it('builds cumulative benchmark and daily excess series', () => {
    const result = buildPortfolioBenchmarkAnalysis(steps, { initialCash: 100000 })

    expect(result.hasBenchmark).toBe(true)
    expect(result.summary.portfolioReturnPct).toBeCloseTo(1)
    expect(result.summary.benchmarkReturnPct).toBeCloseTo(3)
    expect(result.summary.excessReturnPct).toBeCloseTo(-2)
    expect(result.series.map(row => row.date)).toEqual(['2026-01-02', '2026-01-03', '2026-01-04'])
    expect(result.dailyExcessBars).toHaveLength(2)
    expect(result.dailyExcessBars[0].dailyExcessPct).toBeCloseTo(1)
    expect(result.dailyExcessBars[1].dailyExcessPct).toBeCloseTo(-2.9606, 3)
  })

  it('builds rebalance contribution rows from daily excess and weight changes', () => {
    const result = buildPortfolioBenchmarkAnalysis(steps, { initialCash: 100000 })

    expect(result.contributionRows).toHaveLength(2)
    expect(result.contributionRows.find(row => row.date === '2026-01-03')).toMatchObject({
      date: '2026-01-03',
      direction: '领先',
      mainIncrease: '601919 +20.0%',
      mainDecrease: '513130 -10.0%'
    })
    expect(result.contributionRows.find(row => row.date === '2026-01-04')).toMatchObject({
      date: '2026-01-04',
      direction: '落后',
      mainIncrease: '159915 +15.0%',
      mainDecrease: '601919 -12.0%'
    })
  })

  it('does not fabricate benchmark data when detail lacks benchmark fields', () => {
    const result = buildPortfolioBenchmarkAnalysis([
      { date: '2026-01-02', portfolio_value: 100000 },
      { date: '2026-01-03', portfolio_value: 101000 }
    ])

    expect(result.hasBenchmark).toBe(false)
    expect(result.dailyExcessBars).toEqual([])
    expect(result.contributionRows).toEqual([])
  })

  it('formats weight delta summary by largest absolute changes', () => {
    expect(formatWeightDeltaSummary({ A: 0.02, B: -0.31, C: 0.28 }, 2)).toEqual({
      increase: 'C +28.0% / A +2.0%',
      decrease: 'B -31.0%'
    })
  })
})
