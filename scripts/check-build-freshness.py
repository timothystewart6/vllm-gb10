#!/usr/bin/env python3
"""Detect and recover missed image-build dispatches on main.

GitHub's push + paths-filter workflow dispatch is best effort: a push to
main can be recorded by GitHub while a paths-filtered workflow never runs.
On 2026-12-10 the squash merges of PR #188 and PR #189 landed
build-relevant changes on main with zero build-image.yaml runs for their
heads (bd8985c has no check suites and no workflow runs at all), leaving
the published image silently stale.

This guard compares main's head against the latest successful
build-image.yaml run and re-dispatches the trusted build through the same
workflow_dispatch entry point when a build-relevant change has no
successful build. It fails loudly when a dispatch does not materialize as
a run, or when main is stale behind a failed build attempt, so a missed
build can never go silent.

Build-relevant paths are parsed from build-image.yaml itself, so this
guard cannot drift from the build workflow's own trigger filter. Only
trusted main code and GitHub API run metadata are read; nothing from pull
requests or upstream sources is consumed here.
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


ROOT = Path(__file__).resolve().parents[1]
BUILD_WORKFLOW = "build-image.yaml"
MAIN_BRANCH = "main"
MAIN_REF = "refs/heads/main"
DEFAULT_SERVER_URL = "https://github.com"
SHA_PATTERN = re.compile(r"^[0-9a-f]{40}$")
REPOSITORY_PATTERN = re.compile(r"^[^/\s]+/[^/\s]+$")
IN_PROGRESS_STATUSES = frozenset(
    {"queued", "in_progress", "waiting", "requested"}
)
POLL_ATTEMPTS = 12
POLL_SECONDS = 10

FRESH = "fresh"
WAIT = "wait"
DISPATCH = "dispatch"
STALE_FAILED = "stale-failed"


class FreshnessError(RuntimeError):
    """A fail-closed freshness error safe to display in workflow logs."""


class CommandError(FreshnessError):
    """A subprocess failure."""

    def __init__(self, args: Sequence[str], returncode: int, output: str):
        self.args_list = list(args)
        self.returncode = returncode
        self.output = output
        command = " ".join(args)
        detail = output.strip() or "no command output"
        super().__init__(f"Command failed ({returncode}): {command}\n{detail}")


@dataclass(frozen=True)
class CommandResult:
    stdout: str
    returncode: int = 0


class CommandRunner:
    """Small subprocess boundary that can be replaced by a fake in tests."""

    def run(
        self,
        args: Sequence[str],
        *,
        check: bool = True,
    ) -> CommandResult:
        completed = subprocess.run(
            list(args),
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        result = CommandResult(completed.stdout, completed.returncode)
        if check and result.returncode != 0:
            raise CommandError(args, result.returncode, result.stdout)
        return result


@dataclass(frozen=True)
class FreshnessContext:
    repository: str
    head_sha: str
    workflow_ref: str
    server_url: str
    step_summary: Path | None
    plan_only: bool


@dataclass(frozen=True)
class FreshnessDecision:
    action: str
    detail: str


def require_sha(value: str, label: str) -> str:
    if not isinstance(value, str) or not SHA_PATTERN.match(value):
        raise FreshnessError(f"{label} must be a 40-character commit SHA.")
    return value


def require_main_ref(workflow_ref: str) -> str:
    if workflow_ref != MAIN_REF:
        raise FreshnessError(
            "Refusing to run: dispatch this workflow from main."
        )
    return workflow_ref


def context_from_environment(
    environment: dict[str, str],
    plan_only: bool,
) -> FreshnessContext:
    required = ("GITHUB_REPOSITORY", "GITHUB_REF", "GITHUB_SHA")
    missing = [name for name in required if not environment.get(name)]
    if missing:
        raise FreshnessError(
            f"Required environment variables are missing: {', '.join(missing)}."
        )
    repository = environment["GITHUB_REPOSITORY"]
    if not REPOSITORY_PATTERN.match(repository):
        raise FreshnessError(
            "GITHUB_REPOSITORY must be in owner/name form."
        )
    require_main_ref(environment["GITHUB_REF"])
    head_sha = require_sha(environment["GITHUB_SHA"], "GITHUB_SHA")
    server_url = environment.get("GITHUB_SERVER_URL") or DEFAULT_SERVER_URL
    summary_value = environment.get("GITHUB_STEP_SUMMARY")
    return FreshnessContext(
        repository=repository,
        head_sha=head_sha,
        workflow_ref=environment["GITHUB_REF"],
        server_url=server_url.rstrip("/"),
        step_summary=Path(summary_value) if summary_value else None,
        plan_only=plan_only,
    )


def parse_build_relevant_patterns(workflow_text: str) -> list[str]:
    """Extract every paths-filter entry declared in build-image.yaml.

    The build workflow's push filter is the single source of truth for
    build relevance, so a later change to the filter automatically
    changes what this guard considers stale. The parse fails closed: an
    empty result stops the guard instead of guessing.
    """
    patterns: list[str] = []
    in_paths = False
    for raw in workflow_text.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if in_paths:
            if stripped.startswith("- "):
                entry = stripped[2:].strip()
                if entry:
                    patterns.append(entry)
                continue
            in_paths = False
        if stripped == "paths:":
            in_paths = True
    return patterns


def path_is_build_relevant(path: str, patterns: Sequence[str]) -> bool:
    return any(fnmatch.fnmatchcase(path, pattern) for pattern in patterns)


def latest_successful_run(runs: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """Return the newest completed successful run, or None.

    The runs list is expected newest-first, as returned by the Actions
    runs API. A later successful re-run of an older head must not shadow
    a successful build of the current head; callers compare per head.
    """
    for run in runs:
        if run.get("status") == "completed" and run.get("conclusion") == "success":
            return run
    return None


def decide(
    head_sha: str,
    latest_success_sha: str | None,
    runs: Sequence[dict[str, Any]],
    changed_files: Sequence[str] | None,
) -> FreshnessDecision:
    """Pure decision function over run metadata and a build-relevant diff.

    runs are already filtered to main-branch runs of the build workflow.
    changed_files lists build-relevant paths between the latest successful
    build head and head_sha, or is None when no successful build exists to
    compare against.
    """
    require_sha(head_sha, "head_sha")
    if latest_success_sha is not None:
        require_sha(latest_success_sha, "latest_success_sha")
    for run in runs:
        if not isinstance(run, dict) or not isinstance(
            run.get("head_sha"), str
        ):
            raise FreshnessError("Workflow run metadata is malformed.")
        if (
            run["head_sha"] == head_sha
            and run.get("status") in IN_PROGRESS_STATUSES
        ):
            return FreshnessDecision(
                WAIT,
                f"a {run.get('status')} build run for {head_sha[:7]} is "
                "already in flight; re-check on the next tick",
            )
    for run in runs:
        if run["head_sha"] == head_sha and run.get("conclusion") == "success":
            return FreshnessDecision(
                FRESH,
                f"main head {head_sha[:7]} already has a successful image build",
            )
    if latest_success_sha is None:
        # No successful build exists to diff against, so every head state
        # is stale until one build succeeds.
        if any(run["head_sha"] == head_sha for run in runs):
            return FreshnessDecision(
                STALE_FAILED,
                "main has no successful image build and the attempt for "
                f"{head_sha[:7]} did not succeed; review or re-run the "
                f"failed {BUILD_WORKFLOW} run instead of dispatching a "
                "loop of retries",
            )
        return FreshnessDecision(
            DISPATCH,
            "main has no successful image build yet; dispatching "
            f"{BUILD_WORKFLOW} from {MAIN_BRANCH}",
        )
    if not changed_files:
        return FreshnessDecision(
            FRESH,
            "no build-relevant change since the latest successful build "
            f"({latest_success_sha[:7]})",
        )
    if any(run["head_sha"] == head_sha for run in runs):
        return FreshnessDecision(
            STALE_FAILED,
            f"main head {head_sha[:7]} has build-relevant changes but its "
            "build attempt did not succeed; review or re-run the failed "
            f"{BUILD_WORKFLOW} run instead of dispatching a loop of retries",
        )
    return FreshnessDecision(
        DISPATCH,
        f"main head {head_sha[:7]} has build-relevant changes without a "
        f"successful build; dispatching {BUILD_WORKFLOW} from {MAIN_BRANCH}",
    )


RUNS_PAGE_SIZE = 100
MAX_RUN_PAGES = 20


def validate_run_page(page: Any) -> tuple[int, list[dict[str, Any]]]:
    """Validate one Actions runs API page and return (total, runs)."""
    if not isinstance(page, dict):
        raise FreshnessError("Workflow runs API returned an unexpected shape.")
    entries = page.get("workflow_runs")
    total = page.get("total_count")
    if not isinstance(entries, list) or not isinstance(total, int):
        raise FreshnessError("Workflow runs API returned an unexpected shape.")
    for run in entries:
        if not isinstance(run, dict) or not isinstance(
            run.get("head_sha"), str
        ):
            raise FreshnessError("Workflow run metadata is malformed.")
    return total, entries


class GitHubClient:
    def __init__(self, runner: CommandRunner, repository: str):
        self.runner = runner
        self.repository = repository

    def api_json(self, path: str) -> Any:
        result = self.runner.run(["gh", "api", path])
        try:
            return json.loads(result.stdout)
        except json.JSONDecodeError as error:
            raise FreshnessError(
                f"GitHub API returned invalid JSON for {path}."
            ) from error

    def main_runs(self) -> list[dict[str, Any]]:
        """Newest-first main-branch runs of the build workflow.

        Pages are fetched explicitly instead of relying on gh api
        --paginate/--slurp so the guard works with any supported gh
        version. The API returns newest-first order; the loop stops at a
        short page or the reported total, with a hard page cap so a
        misbehaving API cannot loop forever.
        """
        base = (
            f"/repos/{self.repository}/actions/workflows/{BUILD_WORKFLOW}"
            f"/runs?per_page={RUNS_PAGE_SIZE}"
        )
        runs: list[dict[str, Any]] = []
        total: int | None = None
        for page_number in range(1, MAX_RUN_PAGES + 1):
            page = self.api_json(f"{base}&page={page_number}")
            page_total, entries = validate_run_page(page)
            if total is None:
                total = page_total
            runs.extend(
                run for run in entries if run.get("head_branch") == MAIN_BRANCH
            )
            if len(entries) < RUNS_PAGE_SIZE or len(runs) >= total:
                break
        else:
            raise FreshnessError(
                "Workflow runs API exceeded the page cap; refusing to "
                "evaluate partial history."
            )
        return runs

    def dispatch_build(self) -> None:
        self.runner.run(
            [
                "gh",
                "api",
                "-X",
                "POST",
                f"/repos/{self.repository}/actions/workflows/"
                f"{BUILD_WORKFLOW}/dispatches",
                "-f",
                f"ref={MAIN_REF}",
            ]
        )


def changed_build_files(
    runner: CommandRunner,
    built_sha: str,
    head_sha: str,
    patterns: Sequence[str],
) -> list[str]:
    require_sha(built_sha, "built_sha")
    result = runner.run(
        ["git", "diff", "--name-only", built_sha, head_sha]
    )
    files = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    return [
        path for path in files if path_is_build_relevant(path, patterns)
    ]


def poll_for_dispatched_run(
    client: GitHubClient,
    previous_ids: set[int],
    sleep=time.sleep,
) -> dict[str, Any] | None:
    """Wait for a run that did not exist before the dispatch to appear."""
    for _ in range(POLL_ATTEMPTS):
        for run in client.main_runs():
            run_id = run.get("id")
            if (
                isinstance(run_id, int)
                and run_id not in previous_ids
                and run.get("status") in IN_PROGRESS_STATUSES
            ):
                return run
        sleep(POLL_SECONDS)
    return None


def write_step_summary(path: Path | None, lines: Sequence[str]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as summary:
        summary.write("\n".join(lines) + "\n")


def check_freshness(
    context: FreshnessContext,
    client: GitHubClient,
    runner: CommandRunner,
    sleep=time.sleep,
) -> int:
    workflow_path = ROOT / ".github" / "workflows" / BUILD_WORKFLOW
    if not workflow_path.is_file():
        raise FreshnessError(f"{workflow_path} is missing; refusing to guess.")
    patterns = parse_build_relevant_patterns(workflow_path.read_text(encoding="utf-8"))
    if not patterns:
        raise FreshnessError(
            f"{BUILD_WORKFLOW} declares no paths filter; refusing to guess "
            "build relevance."
        )

    runs = client.main_runs()
    previous_ids = {
        run["id"] for run in runs if isinstance(run.get("id"), int)
    }
    latest_success = latest_successful_run(runs)
    latest_success_sha = (
        require_sha(latest_success["head_sha"], "latest_success head_sha")
        if latest_success is not None
        else None
    )

    changed_files: list[str] | None = None
    if latest_success_sha is not None and latest_success_sha != context.head_sha:
        changed_files = changed_build_files(
            runner, latest_success_sha, context.head_sha, patterns
        )

    decision = decide(
        context.head_sha, latest_success_sha, runs, changed_files
    )
    print(f"action={decision.action} detail={decision.detail}")

    summary = [
        "## Build freshness check",
        "",
        f"- action: `{decision.action}`",
        f"- main head: `{context.head_sha}`",
        f"- latest successful build head: "
        f"`{latest_success_sha or 'none'}`",
        f"- detail: {decision.detail}",
    ]

    if decision.action == STALE_FAILED:
        write_step_summary(context.step_summary, summary)
        print(f"ERROR: {decision.detail}", file=sys.stderr)
        return 1

    if decision.action != DISPATCH:
        write_step_summary(context.step_summary, summary)
        return 0

    if context.plan_only:
        write_step_summary(
            context.step_summary, summary + ["", "Plan mode: no dispatch performed."]
        )
        return 0

    client.dispatch_build()
    dispatched = poll_for_dispatched_run(
        client, previous_ids, sleep=sleep
    )
    if dispatched is None:
        write_step_summary(
            context.step_summary,
            summary
            + [
                "",
                f"**ERROR:** the dispatch did not materialize as a run within "
                f"{POLL_ATTEMPTS * POLL_SECONDS} seconds. Dispatch "
                f"{BUILD_WORKFLOW} manually from {MAIN_BRANCH}.",
            ],
        )
        print(
            "ERROR: dispatch of "
            f"{BUILD_WORKFLOW} did not materialize as a workflow run.",
            file=sys.stderr,
        )
        return 1

    url = dispatched.get("html_url") or "unknown URL"
    print(f"Dispatched {BUILD_WORKFLOW} run: {url}")
    write_step_summary(
        context.step_summary, summary + ["", f"Dispatched run: {url}"]
    )
    return 0


def main(argv: Sequence[str] = ()) -> int:
    argv = list(argv)
    plan_only = "--plan" in argv
    unknown = [arg for arg in argv if arg != "--plan"]
    if unknown:
        print(f"Unknown arguments: {unknown}", file=sys.stderr)
        return 2
    try:
        context = context_from_environment(dict(os.environ), plan_only)
        return check_freshness(
            context, GitHubClient(CommandRunner(), context.repository), CommandRunner()
        )
    except FreshnessError as error:
        print(f"Build freshness check failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
