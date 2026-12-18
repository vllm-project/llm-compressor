#!/usr/bin/env python3
"""Decide whether a pull request should be reviewed.

usage: pr_state.py <owner/repo> <number> <reviewer> [--force]

Prints one JSON object: number, head_sha, open, draft, bot_author,
reviewed_at_head, eligible, and reason (why it is not eligible, or null).
--force is for a PR a person asked to have reviewed: it lifts only the
"already reviewed the current head" block. Closed and draft still stop it.
The human review attestation ("I have reviewed this PR") no longer gates
review; it is enforced at merge time by the human-review-attestation
workflow.
Exits non-zero when GitHub cannot be read: callers treat an unreadable state
as "do not review", never as a pass.
"""

from __future__ import annotations

import json
import sys

from github_api import get, paginate


def assess(
    pr: dict,
    reviews: list[dict],
    reviewer: str,
    force: bool = False,
) -> dict:
    head_sha = (pr.get("head") or {}).get("sha") or ""
    if not head_sha:
        raise SystemExit(f"pr_state: #{pr.get('number')} has no head sha")
    state = {
        "number": pr.get("number"),
        "head_sha": head_sha,
        "open": pr.get("state") == "open",
        "draft": bool(pr.get("draft")),
        # A bot opening a PR violates the agentic contributions policy (agents
        # must open drafts; only a human marks one ready). The draft gate
        # catches draft PRs; this catches bot PRs opened (or marked) ready.
        "bot_author": (pr.get("user") or {}).get("type") == "Bot",
        "reviewed_at_head": any(
            (r.get("user") or {}).get("login") == reviewer
            and r.get("state") != "PENDING"
            and r.get("commit_id") == head_sha
            for r in reviews
        ),
    }
    if not state["open"]:
        reason = "closed or merged"
    elif state["draft"]:
        # Agents must open pull requests in draft; only a human may mark one
        # ready for review, so a draft has not been released for review yet.
        reason = "draft"
    elif state["bot_author"]:
        reason = "opened by a bot account"
    elif state["reviewed_at_head"] and not force:
        reason = f"{reviewer} already reviewed the current head"
    else:
        reason = None
    state["eligible"] = reason is None
    state["reason"] = reason
    return state


def main() -> None:
    args = sys.argv[1:]
    force = "--force" in args
    args = [a for a in args if a != "--force"]
    if len(args) != 3:  # noqa: PLR2004
        raise SystemExit(
            "usage: pr_state.py <owner/repo> <number> <reviewer> [--force]"
        )
    repo, number, reviewer = args
    if not number.isdigit():
        raise SystemExit(f"pr_state: {number!r} is not a pull request number")
    pr = get(f"/repos/{repo}/pulls/{number}")
    reviews = paginate(f"/repos/{repo}/pulls/{number}/reviews")
    sys.stdout.write(
        json.dumps(assess(pr, reviews, reviewer, force)) + "\n"
    )


if __name__ == "__main__":
    main()
