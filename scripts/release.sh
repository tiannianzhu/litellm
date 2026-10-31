#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ $# -gt 1 && "${1:-}" != "restart" ]] || [[ $# -eq 1 && ! "${1:-}" =~ ^(check|restart|--pull)$ ]]; then
	echo "Usage: $0 [--pull]" >&2
	echo "       $0 check" >&2
	echo "       $0 restart [service ...]" >&2
	exit 1
fi

command -v docker >/dev/null 2>&1 || {
	echo "docker is required" >&2
	exit 1
}
docker compose version >/dev/null 2>&1 || {
	echo "docker compose is required" >&2
	exit 1
}
command -v git >/dev/null 2>&1 || {
	echo "git is required" >&2
	exit 1
}
readonly PRODUCTION_DIR=litellm/deploy/production
[[ -f "${PRODUCTION_DIR}/.env.production" ]] || {
	echo "${PRODUCTION_DIR}/.env.production is required" >&2
	exit 1
}

LITELLM_VERSION="${LITELLM_VERSION:-$(awk -F '"' '
	/^\[/ { in_project = ($0 == "[project]") }
	in_project && /^[[:space:]]*version[[:space:]]*=/ { print $2; exit }
' pyproject.toml)}"
LITELLM_REVISION="$(git rev-parse HEAD)"
export LITELLM_VERSION LITELLM_REVISION

compose=(
	docker compose --env-file "${PRODUCTION_DIR}/.env.production"
	-f litellm/deploy/compose/docker-compose.yml
	-f "${PRODUCTION_DIR}/compose.yaml"
)

if [[ "${1:-}" == "restart" ]]; then
	shift
	echo "==> Restarting version ${LITELLM_VERSION}${*:+: $*}"
	"${compose[@]}" restart "$@"
	echo "==> Done."
	exit 0
fi

echo "==> Version:  ${LITELLM_VERSION}"
echo "==> Revision: ${LITELLM_REVISION}"

echo "==> Check compose configuration"
echo "==> Images:"
"${compose[@]}" config --images

if [[ "${1:-}" == "check" ]]; then
	echo "==> Check passed."
	exit 0
fi

echo "==> Build and deploy on local host"
if [[ "${1:-}" == "--pull" ]]; then
	"${compose[@]}" build --pull
	"${compose[@]}" pull --policy always --ignore-buildable
else
	"${compose[@]}" build
fi

"${compose[@]}" run --rm litellm migrations
"${compose[@]}" up -d --remove-orphans

echo "==> Done. Released ${LITELLM_VERSION} (${LITELLM_REVISION}) on the local host."
