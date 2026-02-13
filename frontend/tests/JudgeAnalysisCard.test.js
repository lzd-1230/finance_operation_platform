import { mount } from '@vue/test-utils'
import { describe, it, expect } from 'vitest'
import JudgeAnalysisCard from '../src/components/JudgeAnalysisCard.vue'
import StatusBadge from '../src/components/StatusBadge.vue'

describe('JudgeAnalysisCard.vue', () => {
  it('renders diagnosis correctly', () => {
    const wrapper = mount(JudgeAnalysisCard, {
      props: {
        diagnosis: 'Test Diagnosis'
      },
      global: {
        components: { StatusBadge }
      }
    })
    expect(wrapper.find('.diagnosis-content').text()).toBe('Test Diagnosis')
  })

  it('renders cases correctly', () => {
    const cases = [
      { label: 'Case 1', detail: 'Detail 1' },
      { label: 'Case 2', detail: 'Detail 2' }
    ]
    const wrapper = mount(JudgeAnalysisCard, {
      props: { cases },
      global: {
        components: { StatusBadge }
      }
    })
    const caseItems = wrapper.findAll('.case-item')
    expect(caseItems).toHaveLength(2)
    expect(caseItems[0].find('.case-label').text()).toBe('Case 1')
    expect(caseItems[0].find('.case-detail').text()).toBe('Detail 1')
  })

  it('renders issues correctly', () => {
    const issues = ['Issue 1', 'Issue 2']
    const wrapper = mount(JudgeAnalysisCard, {
      props: { issues },
      global: {
        components: { StatusBadge }
      }
    })
    const issueItems = wrapper.findAll('.issues-list li')
    expect(issueItems).toHaveLength(2)
    expect(issueItems[0].text()).toBe('Issue 1')
  })

  it('renders directions correctly', () => {
    const directions = ['Direction 1', 'Direction 2']
    const wrapper = mount(JudgeAnalysisCard, {
      props: { directions },
      global: {
        components: { StatusBadge }
      }
    })
    const directionItems = wrapper.findAll('.direction-step')
    expect(directionItems).toHaveLength(2)
    expect(directionItems[0].find('.step-content').text()).toBe('Direction 1')
    expect(directionItems[0].find('.step-number').text()).toBe('1')
  })

  it('renders status badge correctly', () => {
    const wrapper = mount(JudgeAnalysisCard, {
      props: { status: 'completed' },
      global: {
        components: { StatusBadge }
      }
    })
    const badge = wrapper.findComponent(StatusBadge)
    expect(badge.exists()).toBe(true)
    expect(badge.props('type')).toBe('success')
    expect(badge.props('text')).toBe('已完成')
  })
})
