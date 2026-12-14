import { expect, it, vi } from 'vitest';
import { invoke } from '@tauri-apps/api/core';
import { loadFishingAggregate, collectFishingSessions } from '@/utils/fishingSummary';
import type { FishingStatsResponse } from '@/components/FishingReportPanel';

vi.mock('@tauri-apps/api/core', () => ({ invoke: vi.fn() }));
vi.mock('@/stores/accountStateStore', () => ({
  useAccountStateStore: { getState: () => ({ data: {account_key:'A'} }) },
}));
vi.mock('@/utils/logger', () => ({ loggers: { app: { warn: vi.fn() } } }));
vi.mock('@/i18n', () => ({default:{t:(k:string)=>k}}));
const t0 = Date.parse('2026-12-15T00:26:55+08:00');
const t1 = t0 + 401000;
const row = { id:'pond8-example',session_id:'pond8-example',mode:'阎无殇鱼塘',
  status:'failed',started_at:new Date(t0).toISOString(),ended_at:new Date(t1).toISOString(),
  updated_at:new Date(t1).toISOString(),duration_secs:401,casts:24,catches:23, purple_catches:8,
  meta:{source:'pond8'} };
const data=(key:string,sessions:unknown[])=>({selected_key:key,accounts:[{key:'A'},{key:'B'}],
  stats:{days:{'2026-12-14':{sessions}}}} as unknown as FishingStatsResponse);
it('falls back to the matching account for the finished custom pond session', async () => {
  vi.mocked(invoke).mockResolvedValueOnce(data('A',[])).mockResolvedValueOnce(data('B',[row]));
  const report=await loadFishingAggregate(t0-1000,t1+1000);
  expect(report?.catches.total).toBe(23);
  expect(report?.casts.total).toBe(24);
  expect(report?.durationSecs.total).toBe(401);
  expect(invoke).toHaveBeenLastCalledWith('get_fishing_stats',{accountKey:'B'});
});
it('does not treat the custom pond as either native interval mode', () => {
  const active = data('B',[{...row,status:'running',ended_at:null}]);
  expect(collectFishingSessions(active,t0,t1,'inland_lake_progress')).toHaveLength(0);
  expect(collectFishingSessions(active,t0,t1,'coastal_progress')).toHaveLength(0);
  expect(collectFishingSessions(active,t0,t1)).toHaveLength(0);
});
