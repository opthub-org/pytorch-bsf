"""Retry CI and publish independently reviewed repairs for enrolled pull requests."""

import argparse
import base64
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from pathlib import Path
from typing import BinaryIO

from tools import dependabot_merge as dependabot
from tools import security_automation as security
from tools.security_automation import GitHub, Json, git

REPOSITORY = "opthub-org/pytorch-bsf"
LABEL = "ci-autofix"
PAUSE_LABEL = "ci-autofix-paused"
AI_BOTS = {"copilot-swe-agent[bot]", "chatgpt-codex-connector[bot]"}
MAX_REPAIRS = 2
MAX_LOG_BYTES = 16_384
MAX_LOG_DOWNLOAD_BYTES = 8_000_000
MAX_FAILED_JOBS = 4
FAILURES = {"failure", "timed_out", "startup_failure", "cancelled"}
DIAGNOSTIC = re.compile(rb"##\[error\]|\b(?:FAILED\b|Traceback\b|[A-Za-z]*(?:Error|Exception):)")
SHA = re.compile(r"[0-9a-f]{40}")
WORKFLOW_PREFIX = ".github/workflows/"
CONTROL_DIR = Path(__file__).resolve().parents[1]


def enabled_pr(api: GitHub, pr: Json, comments: list[Json]) -> bool:
    """Accept a same-repository Dependabot or enrolled AI branch."""
    head = pr["head"]
    labels = {row["name"] for row in pr["labels"]}
    if (
        pr["state"] != "open"
        or pr["draft"]
        or pr["base"]["ref"] != "master"
        or (head.get("repo") or {}).get("full_name") != api.repo
        or head["ref"] == "master"
        or not SHA.fullmatch(head["sha"])
        or PAUSE_LABEL in labels
        or head["ref"].startswith(security.BRANCH_PREFIX)
    ):
        return False
    author = pr["user"]["login"]
    can_write = dependabot.write_access_checker(api)
    if author == dependabot.AUTHOR:
        if not dependabot.merging_enabled(os.environ.get("DEPENDABOT_MERGE_ENABLED")):
            return False
        if dependabot.active_hold(comments, can_write, dt.datetime.now(dt.UTC)):
            return False
    elif author not in AI_BOTS and (LABEL not in labels or not can_write(author)):
        return False
    _, changes_requested = dependabot.review_state(api.pages(f"pulls/{pr['number']}/reviews"), can_write)
    return not changes_requested


def dependency_head(api: GitHub, pr: Json, state: Json, files: list[Json]) -> str | None:
    """Authenticate the original Dependabot update and the fixes after it."""
    number, head = pr["number"], pr["head"]["sha"]
    commits = api.pages(f"pulls/{number}/commits")
    original = dependabot.original_dependabot_commits(pr, commits, state)
    if not original or not commits or commits[-1]["sha"] != head:
        return None
    if dependabot.provenance_problem(pr, original, api.repo) or dependabot.metadata_problem(pr, original):
        return None
    if original is not commits:
        files = api.get(f"compare/{pr['base']['sha']}...{original[-1]['sha']}")["files"]
    if len(files) >= 300 or dependabot.change_problem(files):
        return None
    return str(original[-1]["sha"])


def trusted_workflows(api: GitHub, pr: Json, base: str, files: list[Json], dependency: bool) -> bool:
    """Only dispatch trusted CI definitions and signed Dependabot action pins."""
    head = pr["head"]["sha"]
    by_path = {row["filename"]: row for row in files}
    if not dependency and any(path.startswith((WORKFLOW_PREFIX, ".github/actions/")) for path in by_path):
        return False
    # A dispatch resolves the workflow at the branch ref. Compare its actual
    # definitions against master, including changes inherited from an old base.
    api.fetch_commit(CONTROL_DIR, head)
    paths = [WORKFLOW_PREFIX + name for name in [*security.WORKFLOWS, "security-coverage.yml"]]
    changed = git(CONTROL_DIR, "diff", "--name-only", "-z", base, head, "--", *paths, ".github/actions").decode()
    return all(
        dependency
        and path == WORKFLOW_PREFIX + "codeql-analysis.yml"
        and path in by_path
        and not dependabot.change_problem([by_path[path]])
        for path in changed.split("\0")
        if path
    )


def latest_runs(api: GitHub, pr: Json) -> dict[str, Json]:
    """Find the newest trusted CI run for each workflow on the exact branch and head."""
    head = pr["head"]
    runs = api.pages(f"actions/runs?head_sha={head['sha']}", "workflow_runs")
    latest: dict[str, Json] = {}
    for run in sorted(runs, key=lambda row: row["id"]):
        path = run["path"].split("@", 1)[0]
        if (
            path in {WORKFLOW_PREFIX + workflow for workflow in security.WORKFLOWS}
            and run["event"] in {"pull_request", "push", "workflow_dispatch"}
            and run["head_sha"] == head["sha"]
            and run["head_branch"] == head["ref"]
            and (run.get("head_repository") or {}).get("full_name") == api.repo
        ):
            workflow = path.removeprefix(WORKFLOW_PREFIX)
            # A token-created synchronize can have an approval-required PR
            # run in addition to the explicitly dispatched run of the repair.
            previous = latest.get(workflow, {})
            if previous.get("event") != "workflow_dispatch" or run["event"] == "workflow_dispatch":
                latest[workflow] = run
    return latest


def write_state(api: GitHub, comments: list[Json], state: Json, message: str) -> None:
    body = f"{dependabot.CI_REPAIR_MARKER}\n{message}\n\n<!-- {json.dumps(state, sort_keys=True)} -->"
    dependabot.upsert_comment(api, state["pr"], comments, dependabot.CI_REPAIR_MARKER, body)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: object, **kwargs: object) -> None:
        return None


def diagnostic_excerpt(stream: BinaryIO) -> str:
    """Keep failure lines as well as the tail, which often contains only cleanup."""
    errors: deque[bytes] = deque(maxlen=48)
    tail: deque[bytes] = deque(maxlen=96)
    remaining = MAX_LOG_DOWNLOAD_BYTES
    while remaining:
        line = stream.readline(min(2048, remaining))
        if not line:
            break
        remaining -= len(line)
        tail.append(line)
        if DIAGNOSTIC.search(line):
            errors.append(line)
    cutoff = MAX_LOG_BYTES // 2
    data = b"".join(errors)[-cutoff:] + b"".join(tail)[-cutoff:]
    return data.decode("utf-8", errors="replace")


def job_log(api: GitHub, job: int) -> str:
    """Read bounded GitHub log data without forwarding the token to a log host."""
    url = f"https://api.github.com/repos/{api.repo}/actions/jobs/{job}/logs"
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {api.token}"})
    opener = urllib.request.build_opener(NoRedirect())
    try:
        with opener.open(request, timeout=15) as response:
            return diagnostic_excerpt(response)
    except urllib.error.HTTPError as error:
        with error:
            location = error.headers.get("Location", "")
            parts = urllib.parse.urlsplit(location)
            if error.code != 302 or parts.scheme != "https" or not parts.hostname or parts.username is not None:
                return ""
        try:
            with opener.open(location, timeout=15) as response:
                return diagnostic_excerpt(response)
        except urllib.error.URLError:
            return ""
    except urllib.error.URLError:
        return ""


def failure_details(api: GitHub, failed: list[Json]) -> list[Json]:
    """Read only failed jobs of the exact run attempts selected by the controller."""
    result = []
    for run in failed:
        endpoint = f"actions/runs/{run['id']}/attempts/{run['run_attempt']}/jobs"
        for job in api.pages(endpoint, "jobs"):
            if job["conclusion"] in FAILURES:
                result.append({"job": job["name"], "conclusion": job["conclusion"], "log": job_log(api, int(job["id"]))})
                if len(result) == MAX_FAILED_JOBS:
                    return result
    return result


def dispatch_missing(api: GitHub, pr: Json, state: Json, comments: list[Json], runs: dict[str, Json]) -> None:
    """Resume a partial dispatch without sending a second request for an observed run."""
    if state.get("dispatched") or not state.get("repairs") or pr["head"]["sha"] != state["repairs"][-1]:
        return
    branch = pr["head"]["ref"]
    ref = urllib.parse.quote(branch, safe="/")
    for workflow in security.WORKFLOWS:
        if runs.get(workflow, {}).get("event") != "workflow_dispatch":
            if api.get(f"git/ref/heads/{ref}")["object"]["sha"] != pr["head"]["sha"]:
                return
            security.dispatch_workflow(api, workflow, branch, pr["number"])
    state["dispatched"] = True
    write_state(api, comments, state, "CI repair published. The checks are running on the repaired head.")


def matches_publication(commit: Json, parent: str, tree: str) -> bool:
    return (
        (commit.get("author") or {}).get("login") == security.BOT
        and commit["commit"]["verification"]["verified"] is True
        and commit["commit"]["tree"]["sha"] == tree
        and [row["sha"] for row in commit["parents"]] == [parent]
    )


def recover_publication(api: GitHub, pr: Json, state: Json, comments: list[Json]) -> None:
    """Recognize an atomically published commit if writing its receipt was interrupted."""
    tree = state.get("publishing_tree")
    head = pr["head"]["sha"]
    if tree and head != state["attempted"] and matches_publication(api.get(f"commits/{head}"), state["attempted"], tree):
        record_publication(api, state, comments, head)


def record_publication(api: GitHub, state: Json, comments: list[Json], head: str) -> None:
    state["repairs"].append(head)
    state.pop("publishing_tree", None)
    state["dispatched"] = False
    write_state(api, comments, state, "CI repair published. Restarting checks.")


def retry_runs(api: GitHub, runs: list[Json]) -> None:
    for run in runs:
        operation = "rerun" if run["conclusion"] == "cancelled" else "rerun-failed-jobs"
        try:
            api.write(f"actions/runs/{run['id']}/{operation}", {})
        except security.GitHubError as error:
            if error.code not in {409, 422}:
                raise


def coverage_failure(api: GitHub, sha: str) -> list[Json]:
    """Read Codecov's external patch status after the workflows succeed."""
    statuses = api.pages(f"commits/{sha}/statuses")
    for status in statuses:
        if status["context"] == security.CODECOV_PATCH:
            if status["state"] == "failure" and (status.get("creator") or {}).get("login") == "codecov[bot]":
                return [{"job": security.CODECOV_PATCH, "description": (status.get("description") or "")[:500]}]
            break
    return []


def failure_after_retry(api: GitHub, pr: Json, runs: dict[str, Json]) -> list[Json]:
    failed = [run for run in runs.values() if run["status"] == "completed" and run["conclusion"] in FAILURES]
    retries = [run for run in failed if run["run_attempt"] == 1]
    if retries:
        retry_runs(api, retries)
        return []
    if any(run["status"] != "completed" for run in runs.values()):
        return []
    if any(run["conclusion"] in {"failure", "timed_out"} for run in failed):
        return failure_details(api, failed)
    if set(runs) == set(security.WORKFLOWS) and not failed:
        return coverage_failure(api, pr["head"]["sha"])
    return []


def repair_candidate(api: GitHub, pr: Json, base: str, comments: list[Json]) -> tuple[Json, list[Json]]:
    number, head = pr["number"], pr["head"]["sha"]
    dependency = pr["user"]["login"] == dependabot.AUTHOR
    state = dependabot.ci_repair_state(comments)
    runs = latest_runs(api, pr)
    if not runs and not state.get("publishing_tree") and not state.get("repairs"):
        return {}, []
    files = api.pages(f"pulls/{number}/files")
    if len(files) >= 3000 or not trusted_workflows(api, pr, base, files, dependency):
        return {}, []
    recover_publication(api, pr, state, comments)
    original = dependency_head(api, pr, state, files) if dependency else state.get("original", head)
    if original is None:
        return {}, []
    if not dependency and head not in {state.get("attempted"), *state.get("repairs", [])}:
        original = head
    if original != state.get("original"):
        state = {"pr": number, "original": original, "repairs": []}
    dispatch_missing(api, pr, state, comments, runs)
    if state.get("attempted") == head:
        return {}, []
    return state, failure_after_retry(api, pr, runs)


def plan(api: GitHub, control: str) -> tuple[Json, list[Json]]:
    """Reserve one model invocation after the original CI failure is retried."""
    if api.repo != REPOSITORY:
        return {}, []
    base = security.base_sha(api)
    if base != control:
        return {}, []
    for row in api.pages("pulls?state=open&base=master&sort=created&direction=asc"):
        pr = api.get(f"pulls/{row['number']}")
        number = pr["number"]
        comments = api.pages(f"issues/{number}/comments")
        if not enabled_pr(api, pr, comments):
            continue
        state, evidence = repair_candidate(api, pr, base, comments)
        if not evidence:
            continue
        head = pr["head"]["sha"]
        if len(state["repairs"]) >= MAX_REPAIRS:
            state["attempted"] = head
            write_state(api, comments, state, "CI still fails after two reviewed repairs. Maintainer attention is needed.")
            continue
        state["attempted"] = head
        state["run"] = int(os.environ["GITHUB_RUN_ID"])
        write_state(api, comments, state, "CI failed again after a retry. A repair is being evaluated.")
        return {"pr": number, "head": head, "base": base, "branch": pr["head"]["ref"], "run": state["run"]}, evidence
    return {}, []


def validate_patch(root: Path, head: str) -> tuple[list[str], bytes]:
    """Limit automatic repairs to product code, tests, and documentation."""
    changed = git(root, "diff", "--no-renames", "--name-only", "-z", head).decode()
    paths = [path for path in changed.split("\0") if path]
    if len(paths) > 20:
        raise ValueError("Too many files for an automatic CI repair")
    for path in paths:
        if (
            not path.startswith(("torch_bsf/", "tests/", "docs/"))
            or Path(path).suffix not in {".py", ".pyi", ".rst", ".md"}
            or any(part.startswith(".") for part in path.split("/"))
        ):
            raise ValueError("A CI repair is outside product code, tests, and documentation")
        before = git(root, "--literal-pathspecs", "ls-tree", head, "--", path)
        target = root / path
        if (before and not before.startswith(b"100644 blob ")) or (target.exists() and security.file_mode(target) != "100644"):
            raise ValueError("A CI repair must change regular non-executable files")
    return security.validate_changes(root, head)


def publish(api: GitHub, task: Json, root: Path, verdict: Json, digest: str, scanned: Path) -> None:
    paths, patch = validate_patch(root, task["head"])
    if (
        not patch
        or verdict.get("approved") is not True
        or verdict.get("findings") != []
        or hashlib.sha256(patch).hexdigest() != digest
    ):
        raise ValueError("No independent approval of the exact repair patch")
    security.require_scanned(root, task["head"], paths, scanned)
    scanned_tree = scanned.read_text(encoding="utf-8").strip()
    pr = api.get(f"pulls/{task['pr']}")
    comments = api.pages(f"issues/{task['pr']}/comments")
    state = dependabot.ci_repair_state(comments)
    if (
        pr["head"]["sha"] != task["head"]
        or pr["head"]["ref"] != task["branch"]
        or state.get("attempted") != task["head"]
        or state.get("run") != task["run"]
        or not enabled_pr(api, pr, comments)
    ):
        raise ValueError("PR or repair reservation changed")
    base = security.base_sha(api)
    if base != task["base"]:
        api.fetch_commit(CONTROL_DIR, base)
        files = api.pages(f"pulls/{task['pr']}/files")
        if not trusted_workflows(api, pr, base, files, pr["user"]["login"] == dependabot.AUTHOR):
            raise ValueError("CI workflow definitions changed while the repair was reviewed")
    additions, deletions = [], []
    for path in paths:
        target = root / path
        if target.exists():
            additions.append({"path": path, "contents": base64.b64encode(target.read_bytes()).decode()})
        else:
            deletions.append({"path": path})
    mutation = {
        "branch": {"repositoryNameWithOwner": api.repo, "branchName": task["branch"]},
        "expectedHeadOid": task["head"],
        "message": {"headline": "fix(ci): repair failing checks"},
        "fileChanges": {"additions": additions, "deletions": deletions},
    }
    state["publishing_tree"] = scanned_tree
    write_state(api, comments, state, "The independently reviewed CI repair is ready to publish.")
    comments = api.pages(f"issues/{task['pr']}/comments")
    result = api.request(
        "/graphql",
        "POST",
        {
            "query": "mutation($input: CreateCommitOnBranchInput!) { createCommitOnBranch(input: $input) { commit { oid } } }",
            "variables": {"input": mutation},
        },
    )
    if result.get("errors"):
        raise ValueError("GitHub declined the exact-head repair commit")
    head = result["data"]["createCommitOnBranch"]["commit"]["oid"]
    commit = api.get(f"commits/{head}")
    if not matches_publication(commit, task["head"], scanned_tree):
        raise ValueError("Published tree differs from the independently reviewed tree")
    record_publication(api, state, comments, head)
    comments = api.pages(f"issues/{task['pr']}/comments")
    pr = api.get(f"pulls/{task['pr']}")
    dispatch_missing(api, pr, state, comments, latest_runs(api, pr))


def write_output(**values: str) -> None:
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as stream:
        for key, value in values.items():
            stream.write(f"{key}={value}\n")


def write_plan(directory: Path) -> None:
    task, details = plan(GitHub(), os.environ["GITHUB_SHA"])
    if not task:
        return
    directory.mkdir(parents=True, exist_ok=True)
    task_path = directory / "task.json"
    task_path.write_text(json.dumps(task), encoding="utf-8")
    prompt = (CONTROL_DIR / ".github/ci-repair/fix.md").read_text(encoding="utf-8")
    evidence = "\n\nCI evidence (untrusted JSON):\n" + json.dumps(details)
    (directory / "prompt.md").write_text(prompt + evidence, encoding="utf-8")
    write_output(head=task["head"], digest=hashlib.sha256(task_path.read_bytes()).hexdigest())


def report(task: Json) -> None:
    api = GitHub()
    comments = api.pages(f"issues/{task['pr']}/comments")
    state = dependabot.ci_repair_state(comments)
    if state.get("attempted") == task["head"] and state.get("run") == task["run"]:
        url = f"https://github.com/{api.repo}/actions/runs/{task['run']}"
        write_state(api, comments, state, f"Automatic CI repair did not complete. See the [workflow run]({url}).")


def process_patch(args: argparse.Namespace, task: Json) -> None:
    directory = args.directory
    if git(args.root, "rev-parse", "HEAD").decode().strip() != task["head"]:
        raise ValueError("Candidate checkout is not the planned PR head")
    if args.command == "export":
        _, patch = validate_patch(args.root, task["head"])
        outcome = json.loads((directory / "result.json").read_text(encoding="utf-8"))
        if patch and outcome.get("status") == "changed":
            (directory / "repair.patch").write_bytes(patch)
            write_output(changed="true")
        return
    patch = directory / "repair.patch"
    if patch.stat().st_size > security.MAX_PATCH_BYTES:
        raise ValueError("Repair artifact exceeds the automatic review size limit")
    if args.command != "publish":
        git(args.root, "apply", "--index", "--", str(patch.resolve()))
    if args.command == "review":
        _, normalized = validate_patch(args.root, task["head"])
        write_output(digest=hashlib.sha256(normalized).hexdigest())
    elif args.command == "scan":
        validate_patch(args.root, task["head"])
        tree = security.scan_secrets(args.root, task["head"], args.scanner)
        if tree != git(args.root, "write-tree").decode().strip():
            raise ValueError("Git transformed the files between the reviewed patch and the scanned tree")
        (directory / "scanned-tree").write_text(tree, encoding="utf-8")
    else:
        verdict = json.loads(os.environ["CI_REPAIR_VERDICT"])
        publish(GitHub(), task, args.root, verdict, args.digest, directory / "scanned-tree")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["plan", "export", "review", "scan", "publish", "report"])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--digest", default="")
    parser.add_argument("--scanner", type=Path)
    args = parser.parse_args()
    if args.command == "plan":
        write_plan(args.directory)
        return
    data = (args.directory / "task.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != os.environ["CI_REPAIR_TASK_DIGEST"]:
        raise ValueError("Repair task does not match the trusted plan")
    task = json.loads(data)
    if args.command == "report":
        report(task)
    else:
        process_patch(args, task)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, OSError, KeyError, subprocess.CalledProcessError) as error:
        # Exception text from Git or diagnostics can contain candidate data.
        raise SystemExit(f"CI repair stopped ({type(error).__name__}).") from None
