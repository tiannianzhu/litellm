import { useEffect, useState } from "react";

import { BEIJING_TIME_ZONE, beijingDay, nextUsageMidnight, utcDay } from "@/components/shared/date_range_presets";

export function useUsageDay(timeZone: typeof BEIJING_TIME_ZONE | "UTC" = BEIJING_TIME_ZONE): string {
  const formatDay = timeZone === "UTC" ? utcDay : beijingDay;
  const [day, setDay] = useState(() => formatDay(new Date()));
  useEffect(() => {
    let timer: ReturnType<typeof setTimeout>;
    const refresh = () => {
      clearTimeout(timer);
      const now = new Date();
      const today = formatDay(now);
      setDay(today);
      timer = setTimeout(refresh, nextUsageMidnight(today, timeZone) - now.getTime());
    };
    refresh();
    window.addEventListener("focus", refresh);
    return () => {
      clearTimeout(timer);
      window.removeEventListener("focus", refresh);
    };
  }, [formatDay, timeZone]);
  return day;
}
