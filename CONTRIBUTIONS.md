# Contributions

Thank you for your interest in contributing to LLM Compressor! This file describes
how contributions are made to the project, including the policy that applies to
contributions authored by AI agents.

For general contribution guidelines — reporting bugs, claiming work, RFCs, and
development setup — see [CONTRIBUTING.md](CONTRIBUTING.md). For guidance aimed at AI
coding agents working in this repository, see [AGENTS.md](AGENTS.md).

## Agentic contributions policy

LLM Compressor welcomes high-quality contributions regardless of how the code was
written. However, contributions authored in whole or in part by AI agents are subject
to the policy below. These rules exist to keep humans accountable for every change
that lands in the repository and to keep the review process meaningful.

### Human in the loop is mandatory

- Agents **must not** claim issues on their own. Claiming work — commenting on an
  issue to take it, being assigned an issue, or otherwise signaling that the agent is
  working on it — must be done by, or with the explicit approval of, a human.
- Agents **must not** open pull requests without a human in the loop. A human must
  review the final diff, the pull request description, and the test results before the
  pull request is opened.
- A human must be reachable during review to answer questions and make changes the
  reviewers request. Agents may help with follow-up commits, but the human remains
  responsible for the pull request.
- Agents must not review, approve, or merge their own pull requests, and must not
  post the human attestation comment on behalf of a human (see below).

### Pull requests authored by agents

When a human opens a pull request that was authored with the help of an agent:

1. The pull request must follow the [pull request template](.github/PULL_REQUEST_TEMPLATE.md),
   filling in the **Summary**, **Purpose**, **Changes**, and **Testing** sections.
2. The pull request description must disclose that an agent authored or helped author
   the changes, and name the tool used.
3. After opening the pull request, **the original author must comment** on it with
   exactly:

   > I am a human and have reviewed this PR

   This comment attests that a human has reviewed the changes and accepts
   responsibility for them. A GitHub Actions check
   ([`human-review-attestation`](.github/workflows/human-review-attestation.yaml))
   verifies that the pull request author posted this comment, and the pull request
   cannot be merged until the check passes.

Violations of this policy — for example, an agent claiming an issue or opening a pull
request without a human in the loop — may result in the pull request being closed
without review.

## Pull request template

All pull requests must use the [pull request template](.github/PULL_REQUEST_TEMPLATE.md),
which is applied automatically when opening a pull request. It contains four sections:

| Section | Content |
|---------|---------|
| **Summary** | A high-level overview of the pull request. |
| **Purpose** | Why the changes are relevant, valuable, or useful. |
| **Changes** | What changes were made to the code. |
| **Testing** | What experiments were run, including benchmarks and validation. |

## Human review attestation check

The [`human-review-attestation`](.github/workflows/human-review-attestation.yaml)
workflow runs on every pull request and whenever a new comment is added. It passes
only if the original pull request author has commented on the pull request with:

> I am a human and have reviewed this PR

The check fails by default on newly opened pull requests and turns green once the
attestation comment is posted. It exists to enforce the human-in-the-loop requirement
above and applies to **all** pull requests, not only agent-authored ones.

## Code quality requirements

All contributions, human- or agent-authored, must pass the project's quality checks:

```bash
make style    # apply formatting fixes
make quality  # run linting and formatting checks (no fixes)
make test     # run the test suite
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the full development setup instructions.
