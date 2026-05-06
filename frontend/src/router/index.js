import { createRouter, createWebHistory } from 'vue-router'

const routes = [
    {
        path: '/',
        redirect: '/dashboard'
    },
    {
        path: '/dashboard',
        name: 'Dashboard',
        component: () => import('../views/Dashboard.vue'),
        meta: { title: '控制台' }
    },
    {
        path: '/data',
        name: 'DataManage',
        component: () => import('../views/DataManage.vue'),
        meta: { title: '数据管理' }
    },
    {
        path: '/training',
        name: 'Training',
        component: () => import('../views/Training.vue'),
        meta: { title: '训练控制' }
    },
    {
        path: '/backtest',
        name: 'Backtest',
        component: () => import('../views/Backtest.vue'),
        meta: { title: '回测分析' }
    },
    {
        path: '/models',
        name: 'ModelManage',
        component: () => import('../views/ModelManage.vue'),
        meta: { title: '模型管理' }
    },
    {
        path: '/validation',
        name: 'Validation',
        component: () => import('../views/Validation.vue'),
        meta: { title: '模型验证' }
    },
    {
        path: '/prompt-tuning',
        name: 'PromptTuning',
        component: () => import('../views/PromptTuning.vue'),
        meta: { title: 'Prompt 调优' }
    },
    {
        path: '/portfolio',
        name: 'Portfolio',
        component: () => import('../views/Portfolio.vue'),
        meta: { title: '组合交易' }
    },
    {
        path: '/rule-backtest',
        name: 'RuleBacktest',
        component: () => import('../views/RuleBacktest.vue'),
        meta: { title: '策略回测' }
    },
    {
        path: '/strategy-radar',
        name: 'StrategyRadar',
        component: () => import('../views/StrategyRadar.vue'),
        meta: { title: '策略雷达' }
    }
]

const router = createRouter({
    history: createWebHistory(),
    routes
})

router.beforeEach((to, from, next) => {
    document.title = `${to.meta.title || 'RL Finance'} | 强化学习交易系统`
    next()
})

export default router
