import axios from 'axios'

const apiClient = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL || '',
  timeout: 60000
})

export async function sendTravelMessage(payload) {
  const response = await apiClient.post('/api/v1/travel/chat', payload)
  return response.data
}

export async function fetchHealth() {
  const response = await apiClient.get('/api/v1/health')
  return response.data
}
