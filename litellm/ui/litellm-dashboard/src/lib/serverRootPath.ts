/**
 * Canonical holder for the proxy's server root path (e.g. "/litellm" when mounted
 * behind a reverse proxy, "/" at the root). Kept in a tiny leaf module so url/asset
 * helpers can read it without importing — and forcing every test to mock — the large
 * networking module. `networking` re-exports `serverRootPath` and updates it via
 * `setServerRootPath` from its UI-config bootstrap.
 */
export let serverRootPath = "/";

export const getUiConfigPath = () =>
  process.env.NEXT_PUBLIC_LITELLM_UI_CONFIG_PATH ?? "/litellm/.well-known/litellm-ui-config";

export const setServerRootPath = (rootPath: string): void => {
  serverRootPath = rootPath;
};
