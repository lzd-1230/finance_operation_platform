<template>
  <div class="strategy-radar-page">
    <header class="page-header">
      <h1>策略雷达</h1>
      <p class="subtitle">多策略对比扫描，发现最优策略组合</p>
    </header>

    <el-card>
      <div class="coming-soon">
        <el-icon :size="56" style="color: #334155; margin-bottom: 16px"><Aim /></el-icon>
        <h2 style="color: #64748b; font-size: 20px; font-weight: 600; margin-bottom: 8px">策略雷达开发中</h2>
        <p style="color: #475569; font-size: 14px">支持多策略批量回测、雷达图评分对比、策略排名等功能</p>
      </div>
    </el-card>
  </div>
</template>

<script setup>
</script>

<style scoped lang="scss">
.strategy-radar-page {
  padding: 0;
}

.coming-soon {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  padding: 80px 0;
}
</style>
