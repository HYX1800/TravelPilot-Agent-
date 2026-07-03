<script setup>
import { computed, nextTick, onBeforeUnmount, ref, watch } from 'vue'
import * as echarts from 'echarts'

const props = defineProps({
  budgetResult: {
    type: Object,
    default: () => ({})
  }
})

const chartRef = ref(null)
let chartInstance = null

const budgetLabels = {
  accommodation: '住宿',
  food: '餐饮',
  city_transport: '市内交通',
  attraction_tickets: '景点门票',
  other: '其他',
  buffer: '机动预算'
}

const statusLabels = {
  within_budget: '预算内',
  slightly_over_budget: '略超预算',
  over_budget: '明显超预算',
  unknown: '暂无法判断'
}

const chartData = computed(() => {
  const breakdown = props.budgetResult?.breakdown || {}
  return Object.entries(breakdown)
    .filter(([, value]) => Number(value) > 0)
    .map(([name, value]) => ({ name: budgetLabels[name] || name, value }))
})

const statusText = computed(() => statusLabels[props.budgetResult?.status] || props.budgetResult?.status || '暂无')

function renderChart() {
  if (!chartRef.value || chartData.value.length === 0) {
    return
  }

  if (!chartInstance) {
    chartInstance = echarts.init(chartRef.value)
  }

  chartInstance.setOption({
    tooltip: {
      trigger: 'item',
      formatter: '{b}: {c} 元 ({d}%)'
    },
    legend: {
      bottom: 0
    },
    series: [
      {
        name: '预算构成',
        type: 'pie',
        radius: ['42%', '66%'],
        center: ['50%', '45%'],
        avoidLabelOverlap: true,
        data: chartData.value
      }
    ]
  })
}

watch(
  chartData,
  async () => {
    await nextTick()
    renderChart()
  },
  { immediate: true }
)

onBeforeUnmount(() => {
  if (chartInstance) {
    chartInstance.dispose()
    chartInstance = null
  }
})
</script>

<template>
  <section class="panel">
    <div class="panel-header compact">
      <h2>预算分析</h2>
      <p v-if="budgetResult?.estimated_total">估算总额：{{ budgetResult.estimated_total }} 元</p>
      <p v-else>暂无预算估算。</p>
    </div>

    <div v-if="chartData.length" ref="chartRef" class="budget-chart"></div>
    <div v-else class="empty-block">预算明细不足，暂不展示图表。</div>

    <div v-if="budgetResult?.status" class="status-line">
      状态：<strong>{{ statusText }}</strong>
      <span v-if="budgetResult.remaining_budget !== undefined">｜剩余/超出：{{ budgetResult.remaining_budget }} 元</span>
    </div>

    <ul v-if="budgetResult?.advice?.length" class="advice-list">
      <li v-for="item in budgetResult.advice" :key="item">{{ item }}</li>
    </ul>
  </section>
</template>
