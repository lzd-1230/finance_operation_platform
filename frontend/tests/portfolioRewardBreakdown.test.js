import { describe, expect, it } from 'vitest'
import {
  SIMPLE_PORTFOLIO_REWARD_COMPONENTS,
  buildSimplePortfolioRewardSeries
} from '../src/utils/portfolioRewardBreakdown.js'

describe('portfolio reward breakdown', () => {
  it('renders only simplified baseline reward components', () => {
    const episodes = [
      {
        episode: 1,
        reward_breakdown: {
          absolute_return: 1.2,
          alpha_return: -0.4,
          transaction_penalty: -0.1,
          drawdown_penalty: -0.2,
          annualized_return: 999,
          uncertainty_penalty: -888,
          terminal_reward: 777
        }
      }
    ]

    const result = buildSimplePortfolioRewardSeries(episodes)

    expect(result.legendData).toEqual(SIMPLE_PORTFOLIO_REWARD_COMPONENTS.map(c => c.name))
    expect(result.legendData).not.toContain('年化收益')
    expect(result.legendData).not.toContain('不确定性惩罚')
    expect(result.legendData).not.toContain('终局奖励')
    expect(result.series).toHaveLength(4)
    expect(result.series.map(s => s.data[0])).toEqual([1.2, -0.4, -0.1, -0.2])
  })

  it('keeps penalty components negative when legacy data logs positive penalties', () => {
    const result = buildSimplePortfolioRewardSeries([
      {
        episode: 2,
        reward_breakdown: {
          absolute_return: 0.3,
          alpha_return: 0.2,
          transaction_penalty: 0.5,
          drawdown_penalty: 0.7
        }
      }
    ])

    expect(result.series.find(s => s.name === '交易成本').data[0]).toBe(-0.5)
    expect(result.series.find(s => s.name === '回撤扩大惩罚').data[0]).toBe(-0.7)
  })
})
