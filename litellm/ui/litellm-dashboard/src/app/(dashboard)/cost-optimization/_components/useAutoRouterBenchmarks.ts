import { formatDate } from "@/components/networking";
import { $api } from "@/lib/http/api";

import type { DateRange } from "./useDailyActivityRange";

export const useAutoRouterBenchmarks = (
  accessToken: string | null,
  range: DateRange,
  apiKey?: string,
  userId?: string,
) =>
  $api.useQuery(
    "get",
    "/auto_router/benchmarks",
    {
      params: {
        query: {
          start_date: range.from ? formatDate(range.from) : undefined,
          end_date: range.to ? formatDate(range.to) : undefined,
          api_key: apiKey,
          user_id: userId,
        },
      },
    },
    { enabled: Boolean(accessToken && range.from && range.to), retry: false },
  );
