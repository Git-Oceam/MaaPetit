import type { FishingDayDoc, FishingStatsResponse } from '@/components/FishingReportPanel';
import { countFishMapByRarity } from '@/utils/fishRarity';
import { reconcileStaleRunningDays } from '@/utils/fishingSessionStatus';

// 只替换折叠栏。非鱼塘任务始终显示原版，空闲时可通过设置页预览。
export function showPondSummary(config: {
  enabled: boolean;
  collapsed: boolean;
  pondSummary?: boolean;
  pondActive?: boolean;
  fishingActive: boolean;
  preview?: boolean;
}): boolean {
  return config.enabled && config.collapsed && config.pondSummary === true &&
    (config.fishingActive ? config.pondActive === true : config.preview === true);
}

export const compactPriority = ['gold', 'purple', 'blue', 'white'] as const;
export type CompactTier = 'radiant' | typeof compactPriority[number];

export type OverlayRun = {
  id: string;
  account?: string;
  catches: number;
  rate: number;
} & Partial<Record<CompactTier, number>>;

export interface CompactSummary {
  day: string;
  today: number;
  dailyRate: number;
  run: OverlayRun | null;
  tiers: { tier: CompactTier; count: number }[];
}

function safe(n?: number): number {
  return typeof n === 'number' && Number.isFinite(n) && n > 0 ? n : 0;
}

function rate(catches: number, seconds?: number): number {
  return safe(seconds) > 0 ? catches * 3600 / safe(seconds) : 0;
}

// 焕彩是附加标志，不占普通品质的两个位置，也不重复增加总条数。
export function compactTiers(run: OverlayRun | null): CompactSummary['tiers'] {
  if (!run || !safe(run.catches)) return [];
  const tiers: CompactTier[] = compactPriority.filter(tier => safe(run[tier]) > 0).slice(0, 2);
  if (safe(run.radiant)) tiers.unshift('radiant');
  return tiers.map(tier => ({ tier, count: safe(run[tier]) }));
}

function ledgerRun(day?: FishingDayDoc): OverlayRun | null {
  const active = day?.sessions?.find(s => s.status === 'running');
  if (!active || active.session_id.startsWith('pond8-') || active.meta?.source === 'pond8') return null;
  const counts = countFishMapByRarity(active.fish, active.fish_rarity);
  return {
    id: active.session_id,
    catches: safe(active.catches),
    rate: rate(safe(active.catches), active.duration_secs),
    gold: active.gold_rarity_catches ?? counts.gold,
    purple: active.purple_catches ?? counts.purple,
    white: counts.normal,
    radiant: active.radiant_catches,
  };
}

export function compactSummary(
  stats: FishingStatsResponse | null, key: string, live: boolean, pond: boolean,
  snapshot: OverlayRun | null, previous?: CompactSummary,
): CompactSummary {
  const doc = stats?.stats.days?.[key];
  const day = (stats?.selected_key ?? '') + '/' + key;
  const today = safe(doc?.summary?.catches);
  const dailyRate = rate(today, doc?.summary?.duration_secs);
  const candidate = !live ? null : pond ? snapshot : ledgerRun(reconcileStaleRunningDays(stats?.stats.days)[key]);
  const matches = !candidate?.account || candidate.account === stats?.selected_key;
  const run = candidate && matches
    ? { ...candidate, rate: safe(candidate.rate), catches: safe(candidate.catches) }
    : null;
  // 稳住抬头的读数。空竿、吃饭、轮询和展开操作均不触发效率跳动。
  const sameRun = previous?.run?.id === run?.id;
  if (run && previous?.run && sameRun && run.catches === previous.run.catches) {
    run.rate = previous.run.rate;
  }
  const freezeDay = previous?.day === day && sameRun && previous.today === today;
  return {
    day, today, dailyRate: freezeDay ? previous.dailyRate : dailyRate,
    run, tiers: compactTiers(run),
  };
}
