<script setup>
import { ref } from 'vue'

const props = defineProps({
  question: {
    type: String,
    default: ''
  },
  options: {
    type: Array,
    default: () => []
  },
  loading: {
    type: Boolean,
    default: false
  }
})

const emit = defineEmits(['confirm'])
const customFeedback = ref('')

function choose(option) {
  emit('confirm', option)
}

function submitCustom() {
  const value = customFeedback.value.trim()
  if (!value || props.loading) {
    return
  }

  emit('confirm', value)
  customFeedback.value = ''
}
</script>

<template>
  <section v-if="question" class="panel confirm-panel">
    <div class="panel-header compact">
      <h2>需要你确认</h2>
    </div>

    <p class="question-text">{{ question }}</p>

    <div v-if="options.length" class="option-list">
      <button
        v-for="option in options"
        :key="option"
        type="button"
        class="option-button"
        :disabled="loading"
        @click="choose(option)"
      >
        {{ option }}
      </button>
    </div>

    <div class="custom-feedback">
      <input v-model="customFeedback" placeholder="也可以输入你的调整意见" />
      <button type="button" :disabled="loading || !customFeedback.trim()" @click="submitCustom">
        提交反馈
      </button>
    </div>
  </section>
</template>
