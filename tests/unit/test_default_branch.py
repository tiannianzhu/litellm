import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Final

import pytest

ROOT: Final = Path(__file__).resolve().parents[2]


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


def _commit(repo: Path, message: str) -> None:
    _git(repo, "add", ".")
    _git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", message)


@pytest.fixture
def remote_and_clone(tmp_path: Path) -> tuple[Path, Path]:
    seed: Final = tmp_path / "seed"
    seed.mkdir()
    _git(seed, "init", "-q", "-b", "release_branch")
    (seed / "litellm/scripts").mkdir(parents=True)
    for name in (
        "default_branch.py",
        "lint_base_counts.py",
        "ruff_strict_gate.py",
        "type_discipline_gate.py",
        "test_quality_gate.py",
        "type_check_gate.py",
        "gate_slot_lock.py",
    ):
        shutil.copyfile(ROOT / "litellm/scripts" / name, seed / "litellm/scripts" / name)
    shutil.copyfile(ROOT / "Makefile", seed / "Makefile")
    (seed / "litellm").mkdir(exist_ok=True)
    (seed / "litellm" / "example.py").write_text("value = 0\n")
    _commit(seed, "staging base")
    _git(seed, "checkout", "-qb", "main")
    (seed / "litellm" / "example.py").write_text("value = 1\n")
    _commit(seed, "main base")
    remote: Final = tmp_path / "remote.git"
    _git(tmp_path, "clone", "-q", "--bare", str(seed), str(remote))
    _git(remote, "symbolic-ref", "HEAD", "refs/heads/release_branch")
    repo: Final = tmp_path / "clone"
    _git(tmp_path, "clone", "-q", "--single-branch", str(remote), str(repo))
    return remote, repo


def _resolve(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(ROOT / "litellm/scripts" / "default_branch.py"), *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )


def _make(repo: Path, target: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["make", target, "LINT_DEP_INSTALL=", "LINT_DEP_BASE=", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
        env={key: value for key, value in os.environ.items() if key != "BASE_REF"},
    )


def test_explicit_branch_query_follows_remote_switch_without_fetching(remote_and_clone: tuple[Path, Path]) -> None:
    remote, repo = remote_and_clone
    before: Final = _resolve(repo, "--branch")
    assert before.returncode == 0, before.stderr
    assert before.stdout.strip() == "release_branch"
    _git(remote, "symbolic-ref", "HEAD", "refs/heads/main")
    after: Final = _resolve(repo, "--branch")
    assert after.returncode == 0, after.stderr
    assert after.stdout.strip() == "main"
    assert "refs/remotes/origin/main" not in _git(repo, "for-each-ref", "--format=%(refname)", "refs/remotes")
    assert _git(repo, "symbolic-ref", "refs/remotes/origin/HEAD").endswith("/release_branch")


@pytest.mark.parametrize("missing_head", [False, True])
def test_unverifiable_default_never_uses_cached_head(
    remote_and_clone: tuple[Path, Path],
    missing_head: bool,
) -> None:
    remote, repo = remote_and_clone
    if missing_head:
        _git(remote, "symbolic-ref", "HEAD", "refs/heads/missing")
    else:
        _git(repo, "remote", "set-url", "origin", str(remote / "missing"))
    result: Final = _resolve(repo, "--branch")
    assert result.returncode != 0
    assert not result.stdout
    assert "explicit base ref" in result.stderr
    checked: Final = _make(repo, "lint-format-check-changed")
    assert checked.returncode != 0
    assert "No changed" not in checked.stdout


@pytest.mark.parametrize("base_ref", ["HEAD", "origin/release_branch"])
def test_explicit_base_works_without_remote_access(
    remote_and_clone: tuple[Path, Path],
    base_ref: str,
) -> None:
    remote, repo = remote_and_clone
    _git(repo, "remote", "set-url", "origin", str(remote / "missing"))
    result: Final = _resolve(repo, "--base", base_ref)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == base_ref
    checked: Final = _make(repo, "lint-format-check-changed", f"BASE_REF={base_ref}")
    assert checked.returncode == 0, checked.stderr
    assert "No changed litellm Python files" in checked.stdout


def test_shallow_checkout_accepts_only_the_pinned_base_commit(remote_and_clone: tuple[Path, Path]) -> None:
    _, repo = remote_and_clone
    base: Final = _git(repo, "rev-parse", "HEAD")
    _git(repo, "fetch", "--depth=1", "origin", "main")
    _git(repo, "checkout", "--detach", "FETCH_HEAD")
    result: Final = _resolve(repo, "--base", base)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == base
    assert _resolve(repo, "--base", "origin/release_branch").returncode != 0
    assert _resolve(repo, "--base", "0" * len(base)).returncode != 0


def test_format_check_reads_staged_renames(remote_and_clone: tuple[Path, Path]) -> None:
    _, repo = remote_and_clone
    (repo / "litellm" / "before_move.py").write_text("value = 2\n")
    _commit(repo, "add module")
    _git(repo, "mv", "litellm/before_move.py", "litellm/after_move.py")
    checked: Final = _make(repo, "lint-format-check-changed", "BASE_REF=origin/release_branch", "UV_RUN=echo")
    assert checked.returncode == 0, checked.stdout + checked.stderr
    assert "litellm/after_move.py" in checked.stdout
    assert "before_move.py" not in checked.stdout


def _freshness(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from pathlib import Path; "
            "from litellm.scripts.ci_cd.run_migration import _check_branch_freshness; "
            "_check_branch_freshness(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else None)",
            str(repo),
            *args,
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_migration_freshness_refuses_stale_branch_after_switch(remote_and_clone: tuple[Path, Path]) -> None:
    remote, repo = remote_and_clone
    before: Final = _freshness(repo)
    assert before.returncode == 0, before.stderr
    assert "Branch freshness OK" in before.stdout
    _git(remote, "symbolic-ref", "HEAD", "refs/heads/main")
    after: Final = _freshness(repo)
    assert after.returncode == 3
    assert "1 commit(s) behind origin/main" in after.stderr
    overridden: Final = _freshness(repo, "release_branch")
    assert overridden.returncode == 0, overridden.stderr
    _git(repo, "merge", "--ff-only", "origin/main")
    updated: Final = _freshness(repo)
    assert updated.returncode == 0, updated.stderr
    assert "up to date with origin/main" in updated.stdout


def test_migration_freshness_refuses_unavailable_remote(remote_and_clone: tuple[Path, Path]) -> None:
    remote, repo = remote_and_clone
    _git(repo, "remote", "set-url", "origin", str(remote / "missing"))
    result: Final = _freshness(repo)
    assert result.returncode == 3
    assert "Could not discover origin's default branch" in result.stderr
    explicit: Final = _freshness(repo, "release_branch")
    assert explicit.returncode == 3
    assert "git fetch origin release_branch" in explicit.stderr


@pytest.mark.parametrize(
    "gate",
    [
        "ruff_strict_gate",
        "type_discipline_gate",
        "test_quality_gate",
        "type_check_gate",
    ],
)
def test_each_gate_refuses_a_missing_local_base(remote_and_clone: tuple[Path, Path], gate: str) -> None:
    remote, repo = remote_and_clone
    _git(repo, "remote", "set-url", "origin", str(remote / "missing"))
    result: Final = subprocess.run(
        [sys.executable, f"litellm/scripts/{gate}.py"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "Cannot resolve the merge base with local upstream/main" in result.stderr
    assert "make lint-fetch-base" in result.stderr


@pytest.mark.parametrize("target", ["lint-format-check-changed", "lint-test-quality"])
def test_direct_make_target_uses_local_base_without_fetching(remote_and_clone: tuple[Path, Path], target: str) -> None:
    _, repo = remote_and_clone
    _git(repo, "update-ref", "refs/remotes/upstream/main", "HEAD")
    trace: Final = repo.parent / "git-trace.jsonl"
    shutil.copyfile(ROOT / "litellm/scripts" / "check_test_quality.py", repo / "litellm/scripts" / "check_test_quality.py")
    (repo / "tests").mkdir()
    result: Final = subprocess.run(
        ["make", "-o", "install-dev", target, "LINT_DEP_INSTALL=", "UV_RUN=env"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
        env={**{key: value for key, value in os.environ.items() if key != "BASE_REF"}, "GIT_TRACE2_EVENT": str(trace)},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    _assert_offline(trace)


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ((), "upstream/main"),
        (("--base", ""), "upstream/main"),
        (("--base", "origin/release_branch"), "origin/release_branch"),
    ],
)
def test_offline_base_resolution_ignores_environment(
    remote_and_clone: tuple[Path, Path], args: tuple[str, ...], expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote, repo = remote_and_clone
    _git(repo, "update-ref", "refs/remotes/upstream/main", "HEAD")
    _git(repo, "remote", "set-url", "origin", str(remote / "missing"))
    trace: Final = repo.parent / "base-trace.jsonl"
    monkeypatch.setenv("BASE_REF", "HEAD")
    monkeypatch.setenv("GIT_TRACE2_EVENT", str(trace))
    result: Final = _resolve(repo, *args)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == expected
    _assert_offline(trace)


def _assert_offline(trace: Path) -> None:
    events: Final = map(json.loads, trace.read_text().splitlines())
    commands: Final = [event["name"] for event in events if event["event"] == "cmd_name"]
    assert commands and not {"fetch", "ls-remote"}.intersection(commands)
