<script setup>
import { computed, onMounted, ref } from 'vue'
import ChatInput from './components/ChatInput.vue'
import ConversationHistory from './components/ConversationHistory.vue'
import HumanConfirm from './components/HumanConfirm.vue'
import PlanResult from './components/PlanResult.vue'
import { fetchHealth, sendTravelMessage } from './api/travelApi'

const loading = ref(false)
const error = ref('')
const response = ref(null)
const health = ref(null)
const stateSnapshot = ref(loadStateSnapshot())
const conversationHistory = ref(loadConversationHistory())

const stateSnapshotSize = computed(() => {
  try {
    return JSON.stringify(stateSnapshot.value || {}).length
  } catch (err) {
    return 0
  }
})

function loadStateSnapshot() {
  try {
    const rawValue = window.localStorage.getItem('travelpilot_state_snapshot')
    return rawValue ? JSON.parse(rawValue) : {}
  } catch (err) {
    console.warn('state_snapshot 读取失败', err)
    return {}
  }
}

function loadConversationHistory() {
  try {
    const rawValue = window.localStorage.getItem('travelpilot_conversation_history')
    return rawValue ? JSON.parse(rawValue) : []
  } catch (err) {
    console.warn('conversation_history 读取失败', err)
    return []
  }
}

function persistConversationHistory() {
  const latestItems = conversationHistory.value.slice(-12)
  conversationHistory.value = latestItems
  window.localStorage.setItem('travelpilot_conversation_history', JSON.stringify(latestItems))
}

function appendHistory(item) {
  conversationHistory.value.push({
    id: `${Date.now()}_${Math.random().toString(16).slice(2)}`,
    ...item
  })
  persistConversationHistory()
}

function clearHistory() {
  conversationHistory.value = []
  window.localStorage.removeItem('travelpilot_conversation_history')
}

function downloadJson(filename, payload) {
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json;charset=utf-8' })
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  link.click()
  URL.revokeObjectURL(url)
}

function exportConversationHistory() {
  downloadJson(`travelpilot_conversation_${Date.now()}.json`, {
    exported_at: new Date().toISOString(),
    conversation_history: conversationHistory.value,
    state_snapshot: stateSnapshot.value || {},
    latest_trace_id: response.value?.trace_id || ''
  })
}

function exportStateSnapshot() {
  downloadJson(`travelpilot_state_snapshot_${Date.now()}.json`, stateSnapshot.value || {})
}

function saveStateSnapshot(snapshot) {
  stateSnapshot.value = snapshot || {}
  window.localStorage.setItem('travelpilot_state_snapshot', JSON.stringify(stateSnapshot.value))
}

function resetSession() {
  response.value = null
  error.value = ''
  saveStateSnapshot({})
  clearHistory()
}

function resolveErrorMessage(err) {
  const payload = err?.response?.data
  if (payload?.message) {
    return payload.message
  }
  if (typeof payload?.detail === 'string') {
    return payload.detail
  }
  if (Array.isArray(payload?.detail) && payload.detail.length > 0) {
    return payload.detail.map((item) => item.msg || JSON.stringify(item)).join('；')
  }
  return err?.message || '请求失败，请检查后端是否启动。'
}

async function submitTravelRequest(payload) {
  loading.value = true
  error.value = ''

  appendHistory({ role: 'user', content: payload.message })

  try {
    const result = await sendTravelMessage({
      message: payload.message,
      session_id: 'frontend_session_001',
      planning_mode: payload.planning_mode || 'standard',
      previous_state: stateSnapshot.value || {},
      extra_inputs: payload.extra_inputs || {},
      include_debug: Boolean(payload.include_debug)
    })

    response.value = result
    saveStateSnapshot(result.state_snapshot || {})
    appendHistory({
      role: 'assistant',
      content: result.answer || '本轮请求已完成，但后端没有返回 answer。',
      trace_id: result.trace_id
    })
  } catch (err) {
    error.value = resolveErrorMessage(err)
    appendHistory({ role: 'assistant', content: `请求失败：${error.value}` })
  } finally {
    loading.value = false
  }
}

async function submitHumanFeedback(feedback) {
  await submitTravelRequest({
    message: feedback,
    planning_mode: response.value?.data?.summary?.planning_mode || 'standard',
    extra_inputs: {},
    include_debug: Boolean(response.value?.debug && Object.keys(response.value.debug).length > 0)
  })
}

onMounted(async () => {
  try {
    health.value = await fetchHealth()
  } catch (err) {
    health.value = {
      status: 'unavailable',
      error: err?.message || '无法连接后端'
    }
  }
})
</script>

<template>
  <main class="app-shell">
    <header class="app-header">
      <div>
        <p class="eyebrow">RAG · LangGraph · Travel Agent</p>
        <h1>TravelPilot-Agent</h1>
        <p>通过自然语言生成可调整的自由行规划，展示行程、预算、交通建议和参考依据。</p>
      </div>
      <div class="health-card">
        <span>后端状态</span>
        <strong>{{ health?.status || 'checking' }}</strong>
        <small v-if="health?.rag">RAG：{{ health.rag.rag_retrieval_mode }}</small>
        <small>LLM：{{ health?.llm_configured ? '已配置' : '规则兜底' }}</small>
        <small>Embedding：{{ health?.embedding_configured ? '已配置' : '关键词兜底' }}</small>
        <small>State：{{ stateSnapshotSize }} bytes</small>
        <button v-if="stateSnapshotSize > 2" type="button" class="text-button health-action" @click="exportStateSnapshot">导出 State</button>
      </div>
    </header>

    <div v-if="error" class="error-banner">
      {{ error }}
    </div>

    <div class="layout-grid">
      <aside class="left-column">
        <ChatInput :loading="loading" @submit="submitTravelRequest" />
        <HumanConfirm
          v-if="response?.need_human_input"
          :question="response.human_question"
          :options="response.human_options"
          :loading="loading"
          @confirm="submitHumanFeedback"
        />
        <ConversationHistory :items="conversationHistory" @clear="clearHistory" @export="exportConversationHistory" />
        <button type="button" class="secondary-button" @click="resetSession">
          清空本地会话状态
        </button>
      </aside>

      <section class="right-column">
        <PlanResult :response="response" />
      </section>
    </div>
  </main>
</template>
