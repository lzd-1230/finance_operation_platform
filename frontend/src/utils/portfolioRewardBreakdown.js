const toNumber = value => {
  const num = Number(value)
  return Number.isFinite(num) ? num : 0
}

const getBreakdownValue = (episode, primaryKey, fallbackKey = null) => {
  const breakdown = episode?.reward_breakdown || {}
  if (breakdown[primaryKey] !== undefined && breakdown[primaryKey] !== null) {
    return toNumber(breakdown[primaryKey])
  }
  if (fallbackKey && breakdown[fallbackKey] !== undefined && breakdown[fallbackKey] !== null) {
    return toNumber(breakdown[fallbackKey])
  }
  return 0
}

const asPenalty = value => {
  const num = toNumber(value)
  return num <= 0 ? num : -num
}

export const SIMPLE_PORTFOLIO_REWARD_COMPONENTS = [
  {
    name: '绝对收益',
    key: 'absolute_return',
    fallbackKey: 'annualized_return',
    color: '#22c55e',
    normalize: value => toNumber(value)
  },
  {
    name: '相对等权BH超额',
    key: 'alpha_return',
    fallbackKey: 'differential_return',
    color: '#3b82f6',
    normalize: value => toNumber(value)
  },
  {
    name: '交易成本',
    key: 'transaction_penalty',
    color: '#f59e0b',
    normalize: asPenalty
  },
  {
    name: '回撤扩大惩罚',
    key: 'drawdown_penalty',
    color: '#ef4444',
    normalize: asPenalty
  }
]

export const buildSimplePortfolioRewardSeries = episodes => {
  const safeEpisodes = Array.isArray(episodes) ? episodes : []
  const labels = safeEpisodes.map(e => `#${e?.episode ?? '-'}`)
  const legendData = SIMPLE_PORTFOLIO_REWARD_COMPONENTS.map(component => component.name)
  const series = SIMPLE_PORTFOLIO_REWARD_COMPONENTS.map(component => ({
    name: component.name,
    stack: 'reward',
    type: 'bar',
    data: safeEpisodes.map(episode => component.normalize(
      getBreakdownValue(episode, component.key, component.fallbackKey)
    )),
    itemStyle: { color: component.color }
  }))

  return { labels, legendData, series }
}
