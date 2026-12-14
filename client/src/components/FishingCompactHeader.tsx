import { Sparkles } from 'lucide-react';
import type { CompactSummary, CompactTier } from '@/utils/fishingCompact';

const styles: Record<CompactTier, [string, string]> = {
  radiant: ['焕彩', 'bg-fuchsia-400/15 text-fuchsia-200'],
  gold: ['金', 'bg-amber-400/15 text-amber-300'],
  purple: ['紫', 'bg-purple-400/15 text-purple-300'],
  blue: ['蓝', 'bg-sky-400/15 text-sky-300'],
  white: ['白', 'bg-slate-100/10 text-slate-100'],
};

function Quantity({ label, total, rate }: { label: string; total: number; rate: number }) {
  return (
    <span className="inline-flex items-baseline gap-1" aria-label={label + '渔获和每小时效率'}>
      <span className="text-[11px] font-medium text-slate-200">{label}</span>
      <span className="text-[14px] font-bold text-white">{total.toLocaleString('zh-CN')}
        <span className="ml-0.5 text-[10px] font-medium text-slate-300">条</span>
      </span>
      <span className="text-[10px] font-medium text-emerald-300">{rate.toFixed(1)}/时</span>
    </span>
  );
}

export function FishingCompactHeader({ summary }: { summary: CompactSummary }) {
  const { today, dailyRate, run, tiers } = summary;
  return (
    <div className="inline-flex shrink-0 items-center gap-2 whitespace-nowrap tabular-nums leading-none">
      <Quantity label="今日" total={today} rate={dailyRate} />
      <span className="h-3.5 w-px bg-white/20" />
      <Quantity label="本轮" total={run?.catches ?? 0} rate={run?.rate ?? 0} />
      {tiers.length > 0 && (
        <span className="ml-0.5 inline-flex items-center gap-1" aria-label="本轮渔获品质">
          {tiers.map(({ tier, count }) => (
            <span key={tier} className={`inline-flex items-center gap-1 rounded-md px-1.5 py-1 text-[11px] font-semibold ${styles[tier][1]}`}>
              {tier === 'radiant' && <Sparkles className="h-2.5 w-2.5" />}
              {styles[tier][0]}<b>{count}</b>
            </span>
          ))}
        </span>
      )}
    </div>
  );
}
