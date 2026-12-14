import { describe, expect, it } from 'vitest';
import type { FishingStatsResponse } from '@/components/FishingReportPanel';
import { compactSummary, compactTiers, showPondSummary } from '@/utils/fishingCompact';
import { buildFishingOverlayViewModel } from '@/utils/fishingOverlayStats';

const day = '2026-12-13';
const run = { id: 'a', catches: 50, rate: 205.4, white: 20, blue: 6, purple: 20, gold: 4, radiant: 1 };
const stats = (catches: number, duration_secs: number): FishingStatsResponse => ({
  selected_key: 'default', accounts: [],
  stats: { schema_version: 1, scope: 'fishing_stats', account_key: 'default', days: {
    [day]: { summary: { catches, duration_secs, by_mode: {
      '阎无殇鱼塘': { catches, duration_secs, casts: catches, sessions: 1, completed: 0,
        gold_catches: 0, new_catches: 0, unidentified_catches: 0, eats: 0, escaped: 0, timeouts: 0 },
    } } },
  } },
});
describe('native fishing compact header', () => {
  it.each([
    [{}, []],
    [{ white: 3 }, ['white']],
    [{ blue: 1, white: 3 }, ['blue', 'white']],
    [{ purple: 1, blue: 1, white: 3 }, ['purple', 'blue']],
    [{ gold: 2, purple: 1, blue: 1, white: 3 }, ['gold', 'purple']],
    [{ radiant: 1, blue: 2, purple: 3 }, ['radiant', 'purple', 'blue']],
    [{ radiant: 1, gold: 4, purple: 20, white: 2 }, ['radiant', 'gold', 'purple']],
    [{ radiant: 1, gold: 0, blue: 0, white: 2 }, ['radiant', 'white']],
  ] as const)('shows ranked nonzero tiers %j', (counts, expected) => {
    expect(compactTiers({ id: 'one', catches: 50, rate: 200, ...counts }).map(t => t.tier)).toEqual(expected);
  });
  it('separates account day and run, freezes at catch, resets across days and sessions', () => {
    const a = compactSummary(stats(300,7200),day,true,true,run);
    expect([a.today, a.dailyRate, a.run?.catches, a.run?.rate]).toEqual([300,150,50,205.4]);
    expect(a.tiers.map(t => t.count)).toEqual([1,4,20]);
    const b = compactSummary(stats(300,7250),day,true,true,{...run, rate: 180},a);
    expect(b).toEqual(a);
    const c = compactSummary(stats(301,7260),day,true,true,{...run, catches:51, rate:206},b);
    expect(c.dailyRate).toBeCloseTo(301 * 3600 / 7260);
    expect(c.run?.rate).toBe(206);
    const d = compactSummary(stats(301,7260),'2026-12-14',true,true,run,c);
    expect([d.today,d.dailyRate,d.run?.catches]).toEqual([0,0,50]);
    const e = compactSummary(null,day,true,true,{id:'b', catches:0, rate:0},d);
    expect([e.run?.catches, e.run?.rate, e.tiers]).toEqual([0,0,[]]);
    expect(compactSummary(null,day,false,true,run,e).run).toBeNull();
    expect(compactSummary(stats(1,10),day,true,true,{...run,account:'other'}).run).toBeNull();
    expect(compactSummary(stats(1,10),day,true,false,run).run).toBeNull();
  });
  it('recognizes pond mode in the original expanded report', () => {
    const vm = buildFishingOverlayViewModel(stats(100,1800),new Date('2026-12-13T13:00:00+08:00'));
    expect([vm.primaryModeLabel, vm.primaryModeCph]).toEqual(['阎无殇鱼塘',200]);
  });
});

describe('鱼塘本轮摘要开关', () => {
  const pond = { enabled: true, collapsed: true, fishingActive: true, pondActive: true };
  const on = { ...pond, pondSummary: true };

  it('旧配置和关闭状态沿用原生日报', () => {
    expect(showPondSummary(pond)).toBe(false);
    expect(showPondSummary({ ...pond, pondSummary: false })).toBe(false);
    expect(showPondSummary({ ...on, enabled: false })).toBe(false);
  });
  it('折叠时切换，展开时沿用原生日报', () => {
    expect(showPondSummary(on)).toBe(true);
    expect(showPondSummary({ ...on, collapsed: false })).toBe(false);
  });
  it('常驻空闲和其他钓鱼任务保留原生界面，仅空闲预览例外', () => {
    expect(showPondSummary({ ...on, pondActive: false })).toBe(false);
    expect(showPondSummary({ ...on, pondActive: false, preview: true })).toBe(false);
    const idle = { ...on, pondActive: false, fishingActive: false };
    expect(showPondSummary(idle)).toBe(false);
    expect(showPondSummary({ ...idle, preview: true })).toBe(true);
    expect(showPondSummary({ ...idle, preview: true, pondSummary: false })).toBe(false);
  });
});
