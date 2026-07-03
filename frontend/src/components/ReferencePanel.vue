<script setup>
import { computed } from 'vue'

const props = defineProps({
  references: {
    type: Array,
    default: () => []
  },
  ragDiagnostics: {
    type: Object,
    default: () => ({})
  }
})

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

const modeLabels = {
  keyword: '关键词检索',
  keyword_fallback: '关键词兜底',
  vector: '向量检索',
  hybrid: '混合检索'
}

const focusText = computed(() => focusLabels[props.ragDiagnostics?.query_focus] || props.ragDiagnostics?.query_focus || '暂无')
const retrievalModeText = computed(() => modeLabels[props.ragDiagnostics?.retrieval_mode] || props.ragDiagnostics?.retrieval_mode || '暂无')
const queryTerms = computed(() => Array.isArray(props.ragDiagnostics?.query_terms) ? props.ragDiagnostics.query_terms : [])

function formatScore(score) {
  if (score === null || score === undefined || score === '') {
    return ''
  }
  const value = Number(score)
  if (!Number.isFinite(value)) {
    return String(score)
  }
  return value.toFixed(3)
}
</script>

<template>
  <section class="panel">
    <div class="panel-header compact">
      <h2>参考依据</h2>
      <p>展示本轮 RAG 检索命中的资料摘要和不确定性提示。</p>
    </div>

    <div class="rag-diagnostic-card">
      <div>
        <span>问题焦点</span>
        <strong>{{ focusText }}</strong>
      </div>
      <div>
        <span>检索方式</span>
        <strong>{{ retrievalModeText }}</strong>
      </div>
      <div>
        <span>命中资料</span>
        <strong>{{ ragDiagnostics?.hit_count ?? 0 }}</strong>
      </div>
      <div>
        <span>展示依据</span>
        <strong>{{ ragDiagnostics?.reference_count ?? references.length }}</strong>
      </div>
    </div>

    <div v-if="queryTerms.length" class="term-row">
      <span v-for="term in queryTerms.slice(0, 10)" :key="term" class="term-chip">{{ term }}</span>
    </div>

    <div v-if="ragDiagnostics?.vector_error" class="warning-block">
      向量检索未使用或失败：{{ ragDiagnostics.vector_error }}。当前结果可能来自关键词兜底。
    </div>

    <div v-if="references.length === 0" class="empty-block">
      暂无参考依据。可能是本地知识库没有命中，或当前请求不需要 RAG。
    </div>

    <div v-for="(item, index) in references" :key="index" class="list-card reference-card">
      <div class="reference-title-row">
        <strong>{{ item.title || '未命名资料' }}</strong>
        <span v-if="item.category_label" class="mini-badge">{{ item.category_label }}</span>
      </div>
      <p>{{ item.summary }}</p>
      <small>{{ item.source_label }}</small>
      <div class="reference-meta">
        <span v-if="item.retrieval_mode">{{ modeLabels[item.retrieval_mode] || item.retrieval_mode }}</span>
        <span v-if="item.query_focus">焦点：{{ focusLabels[item.query_focus] || item.query_focus }}</span>
        <span v-if="formatScore(item.score)">score：{{ formatScore(item.score) }}</span>
      </div>
      <p v-if="item.uncertainty" class="muted">{{ item.uncertainty }}</p>
    </div>
  </section>
</template>
