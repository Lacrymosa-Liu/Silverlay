# Silverlay 0.8.0 Beta 1 · private integration

This branch starts at the R6 desktop commit. The inputs below are immutable
snapshots captured on 2026-12-29 at 08:31 UTC. All share the development base
`b899d9abd5ae024f27b568a0deecf615eace9135`. Keep source branches untouched.

| Input in merge order | Commit |
| --- | --- |
| `codex/product-editor-ui` | `21f40cb3f61b64354760a142175477aebf557bbd` |
| `codex/portrait-adaptive` | `d41c95841e89417f3d54b986e737b7d062260ef7` |
| `codex/flyaway-reconstruction` | `6af41711fca355334e9b128a1eb2cea5f8b4fdb4` |
| `codex/hair-groom-part` | `bbc84d4eeeb2ae461e05b84e4a67322c17f9842f` |
| `codex/color-auto-style` | `c9611d5babfee30d8231a0db9ee6e52891651c8c` |

## Recovery

Work on `codex/integration-0.8` only. This checkpoint records the inputs before
merging. To resume a partial integration, check each pin with
`git merge-base --is-ancestor <pin> HEAD` and merge only the missing commits
in order with `git merge --no-ff --no-commit <pin>`. Inspect the staged paths,
resolve overlapping edits by hunk, then commit the merge. Do not substitute
moving branch tips.

## Pending checks

Verify both the balance reference and partial portrait fit in analysis.py.
Check the combined hair and recipe paths, desktop startup, film selection,
RAW balance, localized edits, undo and full-resolution export against a
matching stdio MCP replay. No installer, release or physical Windows check.
