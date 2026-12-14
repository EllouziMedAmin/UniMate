# Issue tracker: Local Markdown (`specs/tickets/`)

Implementation specs live in `plans/specs/` (e.g., `plans/specs/SPEC-01-langgraph-brain-hitl.md`), and implementation tickets live as local Markdown files in `specs/tickets/`.

## Conventions

- One feature/spec per directory: `specs/tickets/<feature-slug>/`
- Implementation tickets are one file per ticket at `specs/tickets/<feature-slug>/<NN>-<slug>.md`, numbered from `01` in dependency order (blockers first), never a single combined tickets file.
- Triage state is recorded as a `Status:` line near the top of each ticket file (see `docs/agents/triage-labels.md` for role strings).
- Blocking dependencies are recorded as a `Blocked by:` line near the top (`None (can start immediately)` or ticket numbers/titles).
- Comments and execution notes append to the bottom of the ticket file under a `## Comments` heading.

## When a skill says "publish to the issue tracker"

Create one file per approved ticket under `specs/tickets/<feature-slug>/<NN>-<slug>.md` (creating the directory if needed).

## When a skill says "fetch the relevant ticket"

Read the file at `specs/tickets/<feature-slug>/<NN>-<slug>.md`.

## Frontier & Workflow

- **Frontier:** scan `specs/tickets/<feature-slug>/` for files that are `ready-for-agent` and whose `Blocked by:` tickets are all `done`/`resolved`; lowest number wins.
- **Claim:** update `Status:` when starting work.
- **Complete:** verify acceptance criteria and tests pass, mark ticket resolved, commit, and push to the feature branch before moving to the next ticket.
