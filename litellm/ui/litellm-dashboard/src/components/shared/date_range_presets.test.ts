import moment from "moment";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { beijingDay, beijingDayBounds, presetRange, relativeTimeOptions } from "./date_range_presets";

const calendarDaysSelected = (shortLabel: string): number => {
  const { from, to } = relativeTimeOptions.find((option) => option.shortLabel === shortLabel)!.getValue();
  return moment(to).startOf("day").diff(moment(from).startOf("day"), "days") + 1;
};

describe("relativeTimeOptions", () => {
  beforeEach(() => {
    vi.useFakeTimers({ toFake: ["Date"] });
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it.each([
    ["7d", 7, new Date(2026, 9, 13, 12)],
    ["30d", 30, new Date(2026, 9, 13, 12)],
    ["7d", 7, new Date(2027, 0, 1, 0, 30)],
    ["30d", 30, new Date(2024, 2, 1, 23, 30)],
  ])("selects %s as %i calendar days ending today at %s", (shortLabel, days, now) => {
    vi.setSystemTime(now);

    expect(calendarDaysSelected(shortLabel)).toBe(days);
    const { to } = relativeTimeOptions.find((option) => option.shortLabel === shortLabel)!.getValue();
    expect(moment(to).format("YYYY-MM-DD")).toBe(beijingDay(now));
  });
});

describe("report date presets", () => {
  afterEach(() => vi.useRealTimers());

  it.each(["America/Los_Angeles", "Pacific/Auckland"])(
    "uses Beijing today for inclusive calendar ranges in %s",
    (timezone) => {
      const originalTimezone = process.env.TZ;
      process.env.TZ = timezone;
      try {
        vi.useFakeTimers({ toFake: ["Date"] });
        vi.setSystemTime(new Date("2026-12-31T16:00:00Z"));
        const end = new Date(2027, 0, 1, 23, 59, 59, 999);
        expect(relativeTimeOptions.find((option) => option.shortLabel === "today")?.getValue()).toEqual({
          from: new Date(2027, 0, 1),
          to: end,
        });
        expect(relativeTimeOptions.find((option) => option.shortLabel === "7d")?.getValue()).toEqual({
          from: new Date(2026, 11, 26),
          to: end,
        });
        expect(relativeTimeOptions.find((option) => option.shortLabel === "30d")?.getValue()).toEqual({
          from: new Date(2026, 11, 3),
          to: end,
        });
        expect(relativeTimeOptions.find((option) => option.shortLabel === "7d")?.getValue("2026-12-31")).toEqual({
          from: new Date(2026, 11, 25),
          to: new Date(2026, 11, 31, 23, 59, 59, 999),
        });
        expect(presetRange("last_30_days", "2026-12-31")).toEqual({
          from: new Date(2026, 11, 2),
          to: new Date(2026, 11, 31, 23, 59, 59, 999),
        });
        expect(beijingDayBounds(new Date(2026, 9, 22), new Date(2026, 9, 22))).toEqual({
          from: new Date("2026-10-21T16:00:00.000Z"),
          to: new Date("2026-10-22T15:59:59.999Z"),
        });
        expect(beijingDayBounds(new Date(2026, 2, 7), new Date(2026, 2, 7))).toEqual({
          from: new Date("2026-03-06T16:00:00.000Z"),
          to: new Date("2026-03-07T15:59:59.999Z"),
        });
        expect(beijingDayBounds(new Date(1969, 11, 31), new Date(1969, 11, 31)).to).toEqual(
          new Date("1969-12-31T15:59:59.999Z"),
        );
      } finally {
        if (originalTimezone === undefined) delete process.env.TZ;
        else process.env.TZ = originalTimezone;
      }
    },
  );
});
