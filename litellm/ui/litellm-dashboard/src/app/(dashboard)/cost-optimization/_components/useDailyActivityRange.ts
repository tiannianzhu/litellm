import { useMemo } from "react";
import { createParser, useQueryStates } from "nuqs";

import { dailyActivityAggregatedCall } from "@/components/networking";
import {
  EMPTY_DAILY_ACTIVITY_METADATA,
  toDailyData,
  type DailyActivityMetadata,
  type DailyActivityRequest,
} from "@/components/UsagePage/dailyActivityApi";
import { DailyData } from "@/components/UsagePage/types";
import { presetRange } from "@/components/shared/date_range_presets";
import { spendScopeUserId } from "@/utils/roles";
import { useAggregatedDailyActivity } from "@/app/(dashboard)/usage/_components/hooks/useAggregatedDailyActivity";

const activityDate = createParser({
  parse: (value) => {
    if (!/^\d{4}-\d{2}-\d{2}$/.test(value)) return null;
    const date = new Date(`${value}T12:00:00`);
    return Number.isFinite(date.getTime()) && date.toLocaleDateString("en-CA") === value ? date : null;
  },
  serialize: (value) => value.toLocaleDateString("en-CA"),
});
const activityDates = { activity_from: activityDate, activity_to: activityDate };

export interface DateRange {
  from?: Date;
  to?: Date;
}

export interface DailyActivityScope {
  accessToken: string | null;
  startTime: Date | null;
  endTime: Date | null;
  userId: string | null;
  apiKey: string | null;
}

export interface DailyActivityRange {
  dateValue: DateRange;
  isDefaultRange?: boolean;
  onDateChange: (value: DateRange) => void;
  results: DailyData[];
  metadata: DailyActivityMetadata;
  loading: boolean;
  failed: boolean;
  scope: DailyActivityScope;
}

export type ActivityDateRange = Pick<DailyActivityRange, "dateValue" | "isDefaultRange" | "onDateChange">;

export const useActivityDateRange = (): ActivityDateRange => {
  const initialRange = useMemo(() => presetRange("last_30_days"), []);
  const [params, setParams] = useQueryStates(activityDates);
  const dateValue = useMemo<DateRange>(
    () =>
      params.activity_from && params.activity_to && params.activity_from <= params.activity_to
        ? { from: params.activity_from, to: params.activity_to }
        : initialRange,
    [params.activity_from, params.activity_to, initialRange],
  );
  const onDateChange = (value: DateRange) => {
    void setParams({ activity_from: value.from ?? null, activity_to: value.to ?? null });
  };
  return { dateValue, isDefaultRange: dateValue === initialRange, onDateChange };
};

export interface ScopedActivityInput {
  userId: string | null;
  apiKey?: string | null;
}

export const useScopedDailyActivityRange = (
  accessToken: string | null,
  scope: ScopedActivityInput,
  { dateValue, isDefaultRange, onDateChange }: ActivityDateRange,
): DailyActivityRange => {
  const startTime = dateValue.from ?? null;
  const endTime = dateValue.to ?? null;
  const { userId, apiKey = null } = scope;

  const request = useMemo<DailyActivityRequest | null>(
    () =>
      accessToken && startTime && endTime
        ? {
            accessToken,
            startTime,
            endTime,
            entityIds: userId ? [userId] : null,
            apiKey,
          }
        : null,
    [accessToken, startTime, endTime, userId, apiKey],
  );

  const { data, loading, failed } = useAggregatedDailyActivity({
    fetch: (signal) => dailyActivityAggregatedCall("user", { ...(request as DailyActivityRequest), signal }),
    enabled: request !== null,
    deps: [accessToken, startTime, endTime, userId, apiKey],
  });

  return {
    dateValue,
    isDefaultRange,
    onDateChange,
    results: toDailyData(data),
    metadata: data.metadata ?? EMPTY_DAILY_ACTIVITY_METADATA,
    loading,
    failed,
    scope: { accessToken, startTime, endTime, userId, apiKey },
  };
};

export const useDailyActivityRange = (
  accessToken: string | null,
  userId: string | null,
  userRole: string,
): DailyActivityRange => {
  const dateRange = useActivityDateRange();
  return useScopedDailyActivityRange(accessToken, { userId: spendScopeUserId(userRole, userId) }, dateRange);
};
