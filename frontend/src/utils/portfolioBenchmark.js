const toNumber = (value, fallback = 0) => {
  const n = Number(value)
  return Number.isFinite(n) ? n : fallback
}

const pct = value => value * 100

const getStepValue = (step = {}) => (
  toNumber(step.portfolio_value ?? step.total_value, 0)
)

const getBenchmarkValue = (step = {}, initialCash = 0) => {
  const direct = Number(step.benchmark_value ?? step.equal_weight_benchmark_value)
  if (Number.isFinite(direct) && direct > 0) return direct

  const cumulativeReturn = Number(
    step.benchmark_total_return ??
    step.equal_weight_benchmark_return ??
    step.buy_hold_return
  )
  if (Number.isFinite(cumulativeReturn) && initialCash > 0) {
    return initialCash * (1 + cumulativeReturn)
  }
  return null
}

const calcReturn = (current, previous) => {
  if (!Number.isFinite(current) || !Number.isFinite(previous) || previous <= 0) return 0
  return (current / previous) - 1
}

export const formatWeightDeltaSummary = (weightDelta = {}, limit = 1) => {
  const rows = Object.entries(weightDelta || {})
    .map(([code, delta]) => ({ code, delta: toNumber(delta, 0) }))
    .filter(row => Math.abs(row.delta) > 1e-8)
    .sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta))

  const increases = rows
    .filter(row => row.delta > 0)
    .slice(0, limit)
    .map(row => `${row.code} +${pct(row.delta).toFixed(1)}%`)

  const decreases = rows
    .filter(row => row.delta < 0)
    .slice(0, limit)
    .map(row => `${row.code} ${pct(row.delta).toFixed(1)}%`)

  return {
    increase: increases.join(' / ') || '-',
    decrease: decreases.join(' / ') || '-'
  }
}

export const buildPortfolioBenchmarkAnalysis = (steps = [], options = {}) => {
  const initialCash = toNumber(options.initialCash, 0)
  const cleanSteps = Array.isArray(steps) ? steps : []
  const series = cleanSteps.map((step, index) => {
    const portfolioValue = getStepValue(step)
    const benchmarkValue = getBenchmarkValue(step, initialCash)
    const basePortfolioValue = getStepValue(cleanSteps[0]) || initialCash || portfolioValue || 1
    const baseBenchmarkValue = getBenchmarkValue(cleanSteps[0], initialCash) || initialCash || benchmarkValue || 1
    return {
      index,
      step,
      date: step.date || step.value_date || step.trade_date || `Step ${step.step ?? index + 1}`,
      portfolioValue,
      benchmarkValue,
      portfolioReturnPct: basePortfolioValue > 0 ? pct(portfolioValue / basePortfolioValue - 1) : 0,
      benchmarkReturnPct: benchmarkValue && baseBenchmarkValue > 0
        ? pct(benchmarkValue / baseBenchmarkValue - 1)
        : null
    }
  })

  const hasBenchmark = series.length > 0 && series.every(row => Number.isFinite(row.benchmarkValue))
  if (!hasBenchmark) {
    return {
      hasBenchmark: false,
      summary: {
        portfolioReturnPct: 0,
        benchmarkReturnPct: 0,
        excessReturnPct: 0
      },
      series,
      dailyExcessBars: [],
      contributionRows: []
    }
  }

  const dailyExcessBars = []
  for (let i = 1; i < series.length; i++) {
    const prev = series[i - 1]
    const curr = series[i]
    const portfolioDaily = calcReturn(curr.portfolioValue, prev.portfolioValue)
    const benchmarkDaily = calcReturn(curr.benchmarkValue, prev.benchmarkValue)
    dailyExcessBars.push({
      date: curr.date,
      index: curr.index,
      portfolioDailyPct: pct(portfolioDaily),
      benchmarkDailyPct: pct(benchmarkDaily),
      dailyExcessPct: pct(portfolioDaily - benchmarkDaily),
      turnoverPct: pct(toNumber(curr.step.turnover, 0)),
      cashRatioPct: pct(toNumber(curr.step.cash_ratio, 0))
    })
  }

  const contributionRows = dailyExcessBars
    .filter(row => Math.abs(row.dailyExcessPct) >= 0.01 || row.turnoverPct > 0.01)
    .map(row => {
      const step = series[row.index]?.step || {}
      const deltaSummary = formatWeightDeltaSummary(step.weight_delta || step.applied_weight_delta || {}, 1)
      return {
        ...row,
        direction: row.dailyExcessPct >= 0 ? '领先' : '落后',
        mainIncrease: deltaSummary.increase,
        mainDecrease: deltaSummary.decrease,
        action: step.action_summary || step.action || '-'
      }
    })
    .sort((a, b) => Math.abs(b.dailyExcessPct) - Math.abs(a.dailyExcessPct))
    .slice(0, 30)

  const first = series[0]
  const last = series[series.length - 1]
  const portfolioReturnPct = last?.portfolioReturnPct ?? 0
  const benchmarkReturnPct = last?.benchmarkReturnPct ?? 0

  return {
    hasBenchmark,
    summary: {
      startValue: first?.portfolioValue ?? 0,
      finalValue: last?.portfolioValue ?? 0,
      benchmarkFinalValue: last?.benchmarkValue ?? 0,
      portfolioReturnPct,
      benchmarkReturnPct,
      excessReturnPct: portfolioReturnPct - benchmarkReturnPct
    },
    series,
    dailyExcessBars,
    contributionRows
  }
}
