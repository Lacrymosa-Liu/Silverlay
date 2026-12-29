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

Work on `codex/integration-0.8` only. The original checkpoint is `22a565c`. The merge result is
`16d4c112660db7ba6bc73fd2a17e128052abd395`. To resume a partial integration, check each pin with
`git merge-base --is-ancestor <pin> HEAD` and merge only the missing commits
in order with `git merge --no-ff --no-commit <pin>`. Inspect the staged paths,
resolve overlapping edits by hunk, then commit the merge. Do not substitute
moving branch tips.

## Merge review

The merge commits were `52b2bab`, `9e0d450`, `fce5b76` and `16d4c11`.
There were no unresolved Git conflicts. Among the 162 input paths only
`app/qingying/analysis.py` changed on two branches. The balance intent obtains
the editor reference before preview measurement and uses the dedicated light
meter. The portrait route keeps visibility checks, partial projection and the
manual eye and original lip safeguards. Compared with either parent, all added
and removed lines match the other branch's edit relative to the shared base.

The other 161 blobs match their contributing commits exactly. The portrait
pipeline, stray reconstruction, hair colour and part implementations, colour
engine, R6 desktop controls and colour thumbnail tests were preserved. The
recipe format and the underlying batch and MCP handlers were not replaced.

The source runtime and build label are `0.8.0-beta.1`. Windows source
resources use `0.8.0.1` and the prerelease flag. Nothing was packaged.

## Pending checks

Check the combined hair and recipe paths, desktop startup, film selection,
RAW balance, localized edits, undo and full-resolution export against a
matching stdio MCP replay. No installer, release or physical Windows check.
