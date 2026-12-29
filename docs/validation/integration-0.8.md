# Silverlay 0.8.0 Beta 1 · private integration

## Frozen candidate

The integrated runtime is `3143ecaadb1c028872d1247357f6426336f09510`.
The final pins below supersede the initial snapshot on this page.
All five are ancestors of that commit. No later tips are included.

| Frozen input | Commit | Closing merge |
| --- | --- | --- |
| `codex/product-editor-ui` | `21f40cb3f61b64354760a142175477aebf557bbd` | R6 base |
| `codex/portrait-adaptive` | `dd7cda690da3bbc7b4a173e9156715a12c99fd7a` | `5c32243` |
| `codex/flyaway-reconstruction` | `e2668edff4f0c11c77fadb5c240c4731727d2d31` | `050715c` |
| `codex/hair-groom-part` | `c32c0aacc22b5aa570904704e510a4bb77b8f393` | `dc108ef` |
| `codex/color-auto-style` | `61d7179234ff142fef65fb386df65ee65039cea3` | `3143eca` |

These merges added only the four closing ranges beyond `601d489`.
They changed 17 paths, including six runtime modules. They carry the skin
highlight and mark guards, candidate filtering, hair dye boundary guard,
RAW shadow separation and optional film metering fixes. All 163 non-overlapping
input paths match their frozen blobs. The two edit streams in analysis.py
were checked again. There are no unmerged paths or omitted closing commits.

To recover the combined candidate without moving any branch, use a new path.

```sh
git fetch origin refs/heads/codex/integration-0.8
git worktree add --detach ../Silverlay-0.8-beta1 3143ecaadb1c028872d1247357f6426336f09510
```

## Initial snapshot

These pins were recorded on 2026-12-29 at 08:31 UTC. All share the development base
`b899d9abd5ae024f27b568a0deecf615eace9135`. Keep source branches untouched.

| Input in merge order | Commit |
| --- | --- |
| `codex/product-editor-ui` | `21f40cb3f61b64354760a142175477aebf557bbd` |
| `codex/portrait-adaptive` | `d41c95841e89417f3d54b986e737b7d062260ef7` |
| `codex/flyaway-reconstruction` | `6af41711fca355334e9b128a1eb2cea5f8b4fdb4` |
| `codex/hair-groom-part` | `bbc84d4eeeb2ae461e05b84e4a67322c17f9842f` |
| `codex/color-auto-style` | `c9611d5babfee30d8231a0db9ee6e52891651c8c` |

## Initial recovery point

Work on `codex/integration-0.8` only. The original checkpoint is `22a565c`. The merge result is
`16d4c112660db7ba6bc73fd2a17e128052abd395`. To resume a partial integration, check each pin with
`git merge-base --is-ancestor <pin> HEAD` and merge only the missing commits
in order with `git merge --no-ff --no-commit <pin>`. Inspect the staged paths,
resolve overlapping edits by hunk, then commit the merge. Do not substitute
moving branch tips.

## Initial merge review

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
