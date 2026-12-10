#!/usr/bin/env python3
"""Decide whether a pull request should be reviewed.

usage: pr_state.py <owner/repo> <number> <reviewer> [--force]

Prints one JSON object: number, head_sha, open, draft, bot_author, attested,
reviewed_at_head, eligible, and reason (why it is not eligible, or null).
--force is for a PR a person asked to have reviewed: it lifts only the
"already reviewed the current head" block. Closed, draft and a missing human
review attestation still stop it.
Exits non-zero when GitHub cannot be read: callers treat an unreadable state
as "do not review", never as a pass.
"""

from __future__ import annotations

import json
import sys

from github_api import get, paginate

# Must stay identical to the ATTESTATION constant of
# .github/workflows/human-review-attestation.yaml, which enforces the agentic
# contributions policy in CONTRIBUTING.md. Matched case-insensitively, as a
# substring, in comments and review bodies from the pull request's author.
ATTESTATION = "I have reviewed this PR"


def _says_attestation(body: str | None) -> bool:
    return ATTESTATION.lower() in (body or "").lower()


def attested(
    pr: dict,
    issue_comments: list[dict],
    reviews: list[dict],
    review_comments: list[dict],
) -> bool:
    """True when the PR's author has posted the human review attestation.

    Mirrors the human-review-attestation workflow: a conversation comment, a
    review body that is not dismissed, or an inline review comment, each from
    the author. The pull request description deliberately does not count --
    it is usually written when the PR is opened, often by an agent, while the
    attestation is meant to be a deliberate action by the human author.
    """
    author = (pr.get("user") or {}).get("login")
    if not author:
        return False

    def by_author(item: dict) -> bool:
        return ((item.get("user") or {}).get("login")) == author

    return (
        any(by_author(c) and _says_attestation(c.get("body")) for c in issue_comments)
        or any(
            by_author(r)
            and r.get("state") != "DISMISSED"
            and _says_attestation(r.get("body"))
            for r in reviews
        )
        or any(
            by_author(c) and _says_attestation(c.get("body")) for c in review_comments
        )
    )


def assess(
    pr: dict,
    reviews: list[dict],
    issue_comments: list[dict],
    review_comments: list[dict],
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
        # A PR opened by a bot can never be attested: the attestation must come
        # from the author and is a human-only action.
        "bot_author": (pr.get("user") or {}).get("type") == "Bot",
        "attested": attested(pr, issue_comments, reviews, review_comments),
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
        reason = "opened by a bot account, so it cannot carry a human attestation"
    elif not state["attested"]:
        reason = f'the author has not commented "{ATTESTATION}"'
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
    issue_comments = paginate(f"/repos/{repo}/issues/{number}/comments")
    review_comments = paginate(f"/repos/{repo}/pulls/{number}/comments")
    sys.stdout.write(
        json.dumps(
            assess(pr, reviews, issue_comments, review_comments, reviewer, force)
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
