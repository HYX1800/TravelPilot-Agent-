<script setup>
defineProps({
  items: {
    type: Array,
    default: () => []
  }
})

const emit = defineEmits(['clear', 'export'])
</script>

<template>
  <section class="panel history-panel">
    <div class="panel-header compact history-header">
      <div>
        <h2>对话记录</h2>
        <p>用于联调多轮 state_snapshot 恢复。</p>
      </div>
      <div v-if="items.length" class="history-actions">
        <button type="button" class="text-button" @click="emit('export')">导出</button>
        <button type="button" class="text-button danger" @click="emit('clear')">清空</button>
      </div>
    </div>

    <div v-if="items.length === 0" class="empty-block">
      暂无对话记录。提交一次旅行需求后，这里会记录用户输入和系统回复。
    </div>

    <div v-for="item in items" :key="item.id" class="history-item" :class="item.role">
      <div class="history-meta">
        <strong>{{ item.role === 'user' ? '你' : 'TravelPilot' }}</strong>
        <span v-if="item.trace_id">{{ item.trace_id }}</span>
      </div>
      <p>{{ item.content }}</p>
    </div>
  </section>
</template>
