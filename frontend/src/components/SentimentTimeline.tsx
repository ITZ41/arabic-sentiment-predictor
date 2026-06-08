import { useEffect, useState } from 'react';
import {
  AreaChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Legend,
} from 'recharts';
import { api } from '../services/api';
import type { TrendPoint } from '../types';

interface Props {
  topic: string;
}

export function SentimentTimeline({ topic }: Props) {
  const [data, setData] = useState<TrendPoint[]>([]);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!topic) return;
    setLoading(true);
    api.getTrends(topic)
      .then(res => setData(res.data.data))
      .catch(err => console.error('Trend fetch failed:', err))
      .finally(() => setLoading(false));
  }, [topic]);

  if (loading) return <div className="text-center py-8">جاري التحميل...</div>;
  if (!data.length) return <div className="text-center py-8 text-gray-500">لا توجد بيانات</div>;

  return (
    <div className="w-full h-80" dir="ltr">
      <ResponsiveContainer>
        <AreaChart data={data}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis
            dataKey="period_start"
            tickFormatter={(v) => new Date(v).toLocaleDateString('ar-SA')}
          />
          <YAxis />
          <Tooltip
            labelFormatter={(v) => new Date(v).toLocaleDateString('ar-SA')}
          />
          <Legend />
          <Area
            type="monotone"
            dataKey="positive_count"
            stackId="1"
            stroke="#22c55e"
            fill="#22c55e"
            name="إيجابي"
          />
          <Area
            type="monotone"
            dataKey="neutral_count"
            stackId="1"
            stroke="#eab308"
            fill="#eab308"
            name="محايد"
          />
          <Area
            type="monotone"
            dataKey="negative_count"
            stackId="1"
            stroke="#ef4444"
            fill="#ef4444"
            name="سلبي"
          />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
}
