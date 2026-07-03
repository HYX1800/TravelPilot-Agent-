<script setup>
import { computed, reactive } from 'vue'

const props = defineProps({
  loading: {
    type: Boolean,
    default: false
  }
})

const emit = defineEmits(['submit'])

const examples = [
  '我和女朋友从上海去杭州玩 3 天，预算 3000，喜欢自然风景和美食，想轻松一点。',
  '杭州西湖适合安排多久？',
  '成都适合带孩子玩吗？',
  '从上海到杭州怎么去比较方便？',
  '苏州两天预算 1500 够不够？',
  '我和朋友去杭州 3 天，2 个人，预算 1000，想省钱但别太赶。'
]

const form = reactive({
  message: examples[0],
  planningMode: 'standard',
  destination: '',
  departureCity: '',
  days: '',
  travelers: '',
  budget: '',
  pace: 'relaxed',
  interests: ['nature', 'food'],
  includeDebug: false
})

const canSubmit = computed(() => form.message.trim().length > 0 && !props.loading)

function useExample(example) {
  form.message = example
}

function toggleInterest(value) {
  if (form.interests.includes(value)) {
    form.interests = form.interests.filter((item) => item !== value)
    return
  }

  form.interests.push(value)
}

function toNumberOrNull(value) {
  if (value === '' || value === null || value === undefined) {
    return null
  }

  const parsed = Number(value)
  return Number.isFinite(parsed) ? parsed : null
}

function buildExtraInputs() {
  const extraInputs = {}

  if (form.destination.trim()) {
    extraInputs.destination = form.destination.trim()
  }

  if (form.departureCity.trim()) {
    extraInputs.departure_city = form.departureCity.trim()
  }

  const days = toNumberOrNull(form.days)
  if (days !== null) {
    extraInputs.days = days
  }

  const travelers = toNumberOrNull(form.travelers)
  if (travelers !== null) {
    extraInputs.travelers = travelers
  }

  const budget = toNumberOrNull(form.budget)
  if (budget !== null) {
    extraInputs.budget = budget
  }

  const preferences = {}
  if (form.pace) {
    preferences.pace = form.pace
  }
  if (form.interests.length > 0) {
    preferences.interests = [...form.interests]
  }

  if (Object.keys(preferences).length > 0) {
    extraInputs.preferences = preferences
  }

  return extraInputs
}

function submit() {
  if (!canSubmit.value) {
    return
  }

  emit('submit', {
    message: form.message.trim(),
    planning_mode: form.planningMode,
    extra_inputs: buildExtraInputs(),
    include_debug: form.includeDebug
  })
}
</script>

<template>
  <section class="panel input-panel">
    <div class="panel-header">
      <h2>旅行需求</h2>
      <p>先用自然语言描述，结构化字段可以作为补充。</p>
    </div>

    <div class="example-row">
      <button
        v-for="example in examples"
        :key="example"
        type="button"
        class="example-button"
        @click="useExample(example)"
      >
        {{ example.length > 18 ? example.slice(0, 18) + '...' : example }}
      </button>
    </div>

    <label class="field">
      <span>自然语言需求</span>
      <textarea v-model="form.message" rows="7" placeholder="例如：我和女朋友从上海去杭州玩 3 天，预算 3000，喜欢自然风景和美食，想轻松一点。" />
    </label>

    <div class="field-grid">
      <label class="field">
        <span>规划模式</span>
        <select v-model="form.planningMode">
          <option value="quick">快速规划</option>
          <option value="standard">标准规划</option>
          <option value="deep">深度规划</option>
        </select>
      </label>
      <label class="field">
        <span>目的地</span>
        <input v-model="form.destination" placeholder="杭州" />
      </label>
      <label class="field">
        <span>出发城市</span>
        <input v-model="form.departureCity" placeholder="上海" />
      </label>
      <label class="field">
        <span>天数</span>
        <input v-model="form.days" type="number" min="1" placeholder="3" />
      </label>
      <label class="field">
        <span>人数</span>
        <input v-model="form.travelers" type="number" min="1" placeholder="2" />
      </label>
      <label class="field">
        <span>预算</span>
        <input v-model="form.budget" type="number" min="0" placeholder="3000" />
      </label>
    </div>

    <div class="field">
      <span>兴趣偏好</span>
      <div class="chip-row">
        <button type="button" class="chip" :class="{ active: form.interests.includes('nature') }" @click="toggleInterest('nature')">自然风景</button>
        <button type="button" class="chip" :class="{ active: form.interests.includes('food') }" @click="toggleInterest('food')">美食</button>
        <button type="button" class="chip" :class="{ active: form.interests.includes('culture') }" @click="toggleInterest('culture')">文化历史</button>
        <button type="button" class="chip" :class="{ active: form.interests.includes('shopping') }" @click="toggleInterest('shopping')">购物</button>
      </div>
    </div>

    <label class="field">
      <span>行程节奏</span>
      <select v-model="form.pace">
        <option value="relaxed">轻松</option>
        <option value="normal">适中</option>
        <option value="intensive">紧凑</option>
      </select>
    </label>

    <label class="inline-check">
      <input v-model="form.includeDebug" type="checkbox" />
      <span>返回开发调试信息</span>
    </label>

    <button class="primary-button" :disabled="!canSubmit" @click="submit">
      {{ loading ? '规划中...' : '开始规划' }}
    </button>
  </section>
</template>
