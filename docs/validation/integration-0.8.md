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

## Limited integration checks

Linux x86-64, Python 3.12, PySide6 6.9.2, Qt offscreen, CPU, local native
pixel kernel and a local Debian libGLESv2 compatibility library. Screens
and photo files were kept outside Git. No new algorithm evaluation run.

At `601d489`, 12 selected tests passed across startup, film
thumbnails, automatic balance, covered-eye geometry, retained trims and lip
colour, part fill, silk and stray restoration. An isolated archive containing
only app/ and no photographs produced the same 1097 × 523 logical startup
as R6 at 175%. All six illustrated films could be selected and cleared.
The closing commits did not change the startup UI.

At `3143eca` the desktop and real stdio server both reported
`0.8.0-beta.1`. The GUI imported two local portraits through the import
button with a substituted file picker. A fringe covered the viewer-left
eye. Auto kept the manually entered right trim of −7 and original lip
colour. That face did not qualify for automatic one-eye enlargement.
The allowed enlargement path was checked on a controlled fixture at the
initial checkpoint. Background stray removal at 85 changed the canvas.
Undo and redo restored the saved edit state. On the second photo, part
fill at 65 and silk at 58 each changed the canvas. The two source hashes
were unchanged. Both desktop recipes were loaded through MCP stdio.

All three final full-resolution sRGB 8-bit PNG pairs matched on decoded
RGB. The RAW check used equivalent automatic settings in both clients.
The portrait rows used the exact saved desktop recipes.

| Input and operation | Dimensions | Decoded RGB SHA-256 |
| --- | --- | --- |
| X-T30 3069, balance 85 with detail and Documentary 80 | 6246 × 4170 | `085e0100852874ed14b0080c1d125a645788fb4ed9e696108f98f2bfa466d1ce` |
| Covered eye, portrait recommendation, stray removal | 844 × 1500 | `2af4194c473aae21cba18b057e5eecebc1e171c67ea1196f5d0d9029fdc8877a` |
| Part fill and silk | 560 × 840 | `9af1cc3d13c04fb35c9f779c3d48a79ed9345c4b46519706f0712a06701b7551` |

For the RAW comparison use the registered 3069.RAF from
[the colour source list](../../app/tests/color/sources.csv) in INPUT/RAW.
Use a fresh output directory outside Git.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 QINGYING_GPU=0 python app/tests/color/interop.py INPUT OUTPUT --id 3069 --only balance_auto_documentary
```

The other sources were Enes Akyol's [Pexels 16466403](https://www.pexels.com/photo/16466403/)
under the [Pexels licence](https://www.pexels.com/license/) and the 560 × 840
left panel of the existing window comparison, Hongwei FAN
[Unsplash q09L6bHRdYo](https://unsplash.com/photos/q09L6bHRdYo) under the
[Unsplash licence](https://unsplash.com/license). They were opened only
after import. Neither photo is included in the startup screen.

## Known limits

The first two-thread OpenMP run on `601d489` matched edit parameters but
differed on 7,751 of 26,045,820 pixels in the RAF, up to 20 codes in one
channel after processing. The [colour notes](../../app/tests/color/README.md)
document variable X-Trans decodes. The final comparison followed their
single-thread guidance. Both the version and thread count changed, so this
does not prove a cause or multi-thread determinism. No runtime thread
defaults were changed.

No installer or release was created. There was no physical Windows, macOS,
GPU, broad benchmark, new full suite or blind visual acceptance on this
candidate. The source teams' open issues remain in their handoffs, including
missed faces, ambiguous flyaway candidates, difficult hair texture and RAW
noise or crop-dependent grading. This check covers integration and replay.
