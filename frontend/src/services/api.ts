import axios from 'axios';
import type {
  Alert,
  DialectBreakdown,
  SentimentResponse,
  SentimentSummary,
  TrendData,
} from '../types';

const API_BASE = import.meta.env.VITE_API_URL || 'http://localhost:8000/api/v1';

const client = axios.create({
  baseURL: API_BASE,
  headers: { 'Content-Type': 'application/json' },
});

export const api = {
  // Sentiment
  predict: (text: string) =>
    client.post<SentimentResponse>('/predict', { text }),

  predictBatch: (texts: string[]) =>
    client.post<SentimentResponse[]>('/predict/batch', texts.map(t => ({ text: t }))),

  // Trends
  getTrends: (topic: string, from?: string, to?: string, granularity = 'daily') =>
    client.get<TrendData>('/trends', { params: { topic, from, to, granularity } }),

  getSummary: (topic: string, days = 7) =>
    client.get<SentimentSummary>('/sentiment/summary', { params: { topic, days } }),

  getDialectBreakdown: (topic: string) =>
    client.get<{ topic: string; total_posts: number; breakdowns: DialectBreakdown[] }>(
      '/dialects/breakdown', { params: { topic } }
    ),

  // Alerts
  getAlerts: (topic?: string) =>
    client.get<Alert[]>('/alerts', { params: { topic } }),

  subscribeAlert: (topic: string, channel: 'email' | 'webhook', target: string) =>
    client.post('/alerts/subscribe', { topic, channel, target }),

  // Ingestion
  ingest: (topic: string) =>
    client.post('/ingest', { topic }),
};
