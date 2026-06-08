export interface SentimentResponse {
  label: 'positive' | 'negative' | 'neutral';
  confidence: number;
  positive_score: number;
  negative_score: number;
  neutral_score: number;
  model_version: string;
}

export interface TrendPoint {
  period_start: string;
  positive_count: number;
  negative_count: number;
  neutral_count: number;
  avg_sentiment_score: number;
  post_volume: number;
}

export interface TrendData {
  topic: string;
  granularity: string;
  data: TrendPoint[];
  forecast: Record<string, unknown>[] | null;
}

export interface SentimentSummary {
  topic: string;
  period_start: string;
  period_end: string;
  total_posts: number;
  positive_pct: number;
  negative_pct: number;
  neutral_pct: number;
  avg_confidence: number;
}

export interface DialectBreakdown {
  dialect: string;
  count: number;
  percentage: number;
  avg_sentiment_score: number;
}

export interface Alert {
  id: number;
  topic: string;
  detected_at: string;
  z_score: number;
  direction: 'positive' | 'negative';
  baseline_avg: number;
  current_avg: number;
}
