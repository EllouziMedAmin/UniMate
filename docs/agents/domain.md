# Domain Docs

How the engineering skills should consume UniMate's domain documentation when exploring the codebase.

## Before exploring, read these

- **`GLOSSARY.md`** at the repo root (if present).
- **`docs/adr/`**: read ADRs that touch the area you're about to work in (if present).
- **`PRD.md`**, **`MVP.md`**, and **`plans/SPEC-*.md`**: active product and feature specifications.

If `GLOSSARY.md` or `docs/adr/` don't exist yet, **proceed silently**. Don't flag their absence; don't suggest creating them upfront. The `/domain-modeling` skill creates them lazily when terms or decisions actually get resolved.

## File structure

Single-context repo:

```text
/
├── AGENTS.md
├── PRD.md
├── MVP.md
├── plans/
├── specs/tickets/
├── docs/agents/
├── core/
├── tools/
├── ui/
└── tests/
```

## Use the glossary's vocabulary

Use UniMate's established codebase terms consistently (`AgentRuntime`, `DynamicFallbackProvider`, `PolicyEngine`, `RiskTier`, `ToolRegistry`, `ToolSpec`, `EventBus`, `EventType`, `MemoryStore`, `SupervisorState`, `SqliteSaver`, `MascotWindow`).
