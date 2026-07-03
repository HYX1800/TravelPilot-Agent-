<script setup>
import { computed, ref } from 'vue'
import BudgetChart from './BudgetChart.vue'
import ReferencePanel from './ReferencePanel.vue'

const copyStatus = ref('')

const props = defineProps({
  response: {
    type: Object,
    default: null
  }
})

const intentLabels = {
  travel_planning: '完整旅行规划',
  travel_modify: '行程修改',
  travel_qa: '旅游问答',
  budget_check: '预算分析',
  food_recommend: '美食推荐',
  transport_suggest: '交通建议',
  general_chat: '普通对话'
}

const taskLabels = {
  destination_rag: '检索目的地资料',
  attraction_recommend: '筛选景点',
  food_recommend: '筛选美食',
  transport_suggest: '生成交通建议',
  budget_estimate: '估算预算',
  generate_itinerary: '生成分日行程',
  optimize_itinerary: '优化已有行程'
}

const statusLabels = {
  pending: '待执行',
  running: '执行中',
  success: '成功',
  failed: '失败',
  skipped: '跳过'
}

const focusLabels = {
  duration: '游玩时长',
  food: '美食',
  transport: '交通',
  budget: '预算',
  family: '亲子/家庭',
  crowd: '人流与排队',
  attraction: '景点',
  general: '通用'
}

const summary = computed(() => props.response?.data?.summary || {})
const itinerary = computed(() => props.response?.data?.itinerary || {})
const planningProgress = computed(() => props.response?.data?.planning_progress || [])
const nextActions = computed(() => props.response?.data?.next_actions || [])
const attractions = computed(() => props.response?.data?.attractions || [])
const foods = computed(() => props.response?.data?.foods || [])
const transportResult = computed(() => props.response?.data?.transport_result || {})
const budgetResult = computed(() => props.response?.data?.budget_result || {})
const references = computed(() => props.response?.data?.reference_summaries || [])
const ragDiagnostics = computed(() => props.response?.data?.rag_diagnostics || {})

const isPlanningLike = computed(() => ['travel_planning', 'travel_modify'].includes(props.response?.primary_intent))
const isQa = computed(() => props.response?.primary_intent === 'travel_qa')
const isFood = computed(() => props.response?.primary_intent === 'food_recommend')
const isTransport = computed(() => props.response?.primary_intent === 'transport_suggest')
const isBudget = computed(() => props.response?.primary_intent === 'budget_check')

function listText(items, key = 'name') {
  if (!Array.isArray(items) || items.length === 0) {
    return '暂无'
  }

  return items.map((item) => item?.[key]).filter(Boolean).join('、') || '暂无'
}

function labelIntent(value) {
  return intentLabels[value] || value || '暂无'
}

function labelTask(task) {
  return task.task_label || taskLabels[task.task_type] || task.task_type || '未知任务'
}

function labelStatus(value) {
  return statusLabels[value] || value || '未知'
}


async function copyTraceId() {
  if (!props.response?.trace_id) {
    return
  }

  try {
    await navigator.clipboard.writeText(props.response.trace_id)
    copyStatus.value = '已复制 Trace ID'
  } catch (err) {
    copyStatus.value = '复制失败，请手动复制'
  }

  window.setTimeout(() => {
    copyStatus.value = ''
  }, 1800)
}

function downloadCurrentResult() {
  if (!props.response) {
    return
  }

  const payload = JSON.stringify(props.response, null, 2)
  const blob = new Blob([payload], { type: 'application/json;charset=utf-8' })
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  const traceId = props.response.trace_id || `travelpilot_${Date.now()}`
  link.href = url
  link.download = `${traceId}.json`
  link.click()
  URL.revokeObjectURL(url)
}
</script>

<template>
  <section class="result-stack">
    <section class="panel result-panel">
      <div class="panel-header panel-header-with-action">
        <div>
          <h2>规划结果</h2>
          <p v-if="response?.trace_id">Trace：{{ response.trace_id }}</p>
        </div>
        <div v-if="response" class="result-actions">
          <button v-if="response.trace_id" type="button" class="secondary-button small-button" @click="copyTraceId">
            复制 Trace
          </button>
          <button type="button" class="secondary-button small-button" @click="downloadCurrentResult">
            导出 JSON
          </button>
        </div>
      </div>
      <p v-if="copyStatus" class="copy-status">{{ copyStatus }}</p>

      <div v-if="!response" class="empty-block">
        还没有规划结果。提交旅行需求后，这里会展示行程、预算和参考依据。
      </div>

      <template v-else>
        <div class="answer-card" :class="{ qa: isQa, food: isFood, transport: isTransport, budget: isBudget }">
          <div class="intent-badge-row">
            <span class="intent-badge">{{ labelIntent(response.primary_intent) }}</span>
            <span v-if="ragDiagnostics?.query_focus" class="intent-badge light">
              {{ focusLabels[ragDiagnostics.query_focus] || ragDiagnostics.query_focus }}
            </span>
          </div>
          <p>{{ response.answer }}</p>
        </div>

        <div class="summary-grid">
          <div>
            <span>意图</span>
            <strong>{{ labelIntent(response.primary_intent) }}</strong>
          </div>
          <div>
            <span>是否需确认</span>
            <strong>{{ response.need_human_input ? '是' : '否' }}</strong>
          </div>
          <div>
            <span>目的地</span>
            <strong>{{ summary.destination || '暂无' }}</strong>
          </div>
          <div>
            <span>预算</span>
            <strong>{{ summary.budget || '暂无' }}</strong>
          </div>
          <div>
            <span>出发城市</span>
            <strong>{{ summary.departure_city || '暂无' }}</strong>
          </div>
          <div>
            <span>天数</span>
            <strong>{{ summary.days || '暂无' }}</strong>
          </div>
          <div>
            <span>人数</span>
            <strong>{{ summary.travelers || '暂无' }}</strong>
          </div>
          <div>
            <span>模式</span>
            <strong>{{ summary.planning_mode || 'standard' }}</strong>
          </div>
        </div>
      </template>
    </section>

    <section v-if="response" class="panel">
      <div class="panel-header compact">
        <h2>规划过程</h2>
        <p>这里展示的是面向用户的简化过程，不是完整内部日志。</p>
      </div>
      <div v-if="planningProgress.length" class="progress-list">
        <div v-for="task in planningProgress" :key="task.task_type" class="progress-item" :class="task.status">
          <span>{{ labelTask(task) }}</span>
          <strong>{{ labelStatus(task.status) }}</strong>
          <small v-if="task.output_summary?.retrieval_mode">检索：{{ task.output_summary.retrieval_mode }}</small>
          <small v-if="task.output_summary?.hit_count !== undefined">命中：{{ task.output_summary.hit_count }}</small>
          <small v-if="task.error">{{ task.error }}</small>
        </div>
      </div>
      <div v-else class="empty-block">暂无规划过程。</div>
    </section>

    <section v-if="isQa && response" class="panel qa-panel">
      <div class="panel-header compact">
        <h2>问答视图</h2>
        <p>本视图重点展示答案焦点、参考依据和不确定性提示。</p>
      </div>
      <div class="qa-meta-grid">
        <div>
          <span>问题焦点</span>
          <strong>{{ focusLabels[ragDiagnostics?.query_focus] || ragDiagnostics?.query_focus || '暂无' }}</strong>
        </div>
        <div>
          <span>参考命中</span>
          <strong>{{ ragDiagnostics?.hit_count ?? 0 }}</strong>
        </div>
        <div>
          <span>检索方式</span>
          <strong>{{ ragDiagnostics?.retrieval_mode || '暂无' }}</strong>
        </div>
      </div>
    </section>

    <section v-if="(isPlanningLike || isQa) && attractions.length" class="panel">
      <div class="panel-header compact">
        <h2>景点线索</h2>
      </div>
      <div class="card-grid">
        <div v-for="item in attractions" :key="item.name" class="list-card">
          <strong>{{ item.name }}</strong>
          <p>{{ item.reason || item.description || '暂无推荐理由。' }}</p>
          <small v-if="item.suggested_duration">建议时长：{{ item.suggested_duration }}</small>
        </div>
      </div>
    </section>

    <section v-if="(isPlanningLike || isFood) && foods.length" class="panel">
      <div class="panel-header compact">
        <h2>{{ isFood ? '美食推荐' : '美食线索' }}</h2>
        <p v-if="isFood">美食推荐请求会优先展示可直接消费的清单。</p>
      </div>
      <div class="card-grid">
        <div v-for="item in foods" :key="item.name" class="list-card food-card">
          <strong>{{ item.name }}</strong>
          <p>{{ item.reason || item.description || '暂无推荐理由。' }}</p>
          <small v-if="item.category">类型：{{ item.category }}</small>
        </div>
      </div>
    </section>

    <section v-if="transportResult?.recommended_options?.length" class="panel">
      <div class="panel-header compact">
        <h2>{{ isTransport ? '交通方案' : '交通建议' }}</h2>
      </div>
      <div
        v-for="(option, index) in transportResult.recommended_options || []"
        :key="index"
        class="list-card transport-card"
      >
        <strong>{{ option.mode }}</strong>
        <p>{{ option.route }}</p>
        <p>{{ option.reason }}</p>
      </div>
      <div v-if="transportResult?.city_transport?.length" class="sub-section">
        <h3>市内交通</h3>
        <ul class="advice-list">
          <li v-for="item in transportResult.city_transport" :key="item.title || item.mode">
            <strong>{{ item.title || item.mode }}：</strong>{{ item.description || item.reason }}
          </li>
        </ul>
      </div>
      <p v-if="transportResult.uncertainty" class="muted">
        {{ transportResult.uncertainty }}
      </p>
    </section>

    <BudgetChart v-if="response && (isPlanningLike || isBudget || Object.keys(budgetResult).length)" :budget-result="budgetResult" />

    <section v-if="itinerary?.daily_plans?.length" class="panel">
      <div class="panel-header compact">
        <h2>分日行程</h2>
        <p v-if="itinerary.total_days">共 {{ itinerary.total_days }} 天</p>
      </div>
      <div v-for="day in itinerary.daily_plans" :key="day.day" class="day-card">
        <h3>第 {{ day.day }} 天：{{ day.theme }}</h3>
        <p><strong>上午：</strong>{{ day.morning?.description }}</p>
        <p><strong>下午：</strong>{{ day.afternoon?.description }}</p>
        <p><strong>晚上：</strong>{{ day.evening?.description }}</p>
        <p v-if="day.notes?.length" class="muted"><strong>提醒：</strong>{{ day.notes.join('；') }}</p>
      </div>
    </section>

    <section v-if="nextActions.length" class="panel">
      <div class="panel-header compact">
        <h2>下一步建议</h2>
      </div>
      <ul class="advice-list">
        <li v-for="item in nextActions" :key="item">{{ item }}</li>
      </ul>
    </section>

    <section v-if="response?.debug && Object.keys(response.debug).length" class="panel debug-panel">
      <div class="panel-header compact">
        <h2>开发调试信息</h2>
        <p>仅在请求 include_debug=true 时返回。</p>
      </div>
      <pre>{{ JSON.stringify(response.debug, null, 2) }}</pre>
    </section>

    <ReferencePanel
      v-if="response"
      :references="references"
      :rag-diagnostics="ragDiagnostics"
    />
  </section>
</template>
