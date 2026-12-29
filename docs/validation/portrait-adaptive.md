# Portrait validation on private local files

The comparison runner uses batch detection on an 1800 px proxy and
`batch.auto_pair`. It calls the regular preview renderer or exports a full
size sRGB PNG, checks its dimensions and ICC tag, and reads it back. There
are no network requests or required new packages. Run it from `app/` in
the environment described in the build guide.

```sh
python -m pytest -q tests/test_portrait_benchmark.py
python -m tests.portrait_benchmark /private/manifest.json /private/development --split dev --directions moderate auto surface strong
python -m tests.portrait_benchmark /private/manifest.json /private/native --split dev --edge 0 --directions auto
```

The manifest is a UTF-8 JSON array with one record per original. Each record
needs `id` (ASCII letters, digits, dash or underscore), `split` (`dev` or
`blind`), `file` relative to the manifest directory, lowercase `sha256` of
the original file, `source`, `author` and `license`. Check that the credits
and rights cover the intended use. Keep the manifest, source files, all
renderings and their credit records outside the repository. Separate shoots
and people across splits wherever possible. The runner rejects duplicate
digests even across splits. Lock the candidate before running `--split blind`.

Use an empty output directory, or supply `--ids` with the remaining IDs to
continue without overwriting any case. Each folder contains a full-frame
comparison, a face crop and unscaled eye and cheek samples per detection,
with the source at left followed by directions in command order. Use
`--keep` to retain each rendered image. The JSON records dimensions, RGB
hashes, the applied options, the analysis report and any geometry prediction.
An undetected face remains in the record.

The first matrix isolates the portrait from global lighting, background,
detail and hair options. It uses `natural` with `look=per_photo`, all people,
and the following settings. Named looks and individual subject treatments
are also accepted. In groups the application's per-person assignments apply.

|Direction|Strength|Shape|Makeup|Makeup strength|
|---|---:|---:|---|---:|
|moderate|75|48|soft|40|
|auto|96|82|soft|78|
|surface|96|0|none|0|
|strong|100|94|defined|82|

Zone diagnostics sample a common unedited semantic grid. They report mean
absolute 8-bit RGB difference and count pixels with any channel changing by
more than two. The skin region intersects the precise mesh with face confidence
of at least 200/255. Other regions require 240/255. Missing zones have no
confident support. These are model-dependent diagnostics. Inspect real edges,
lighting, texture, expression and identity separately. The `surface` case may
still include local features and face-to-neck tone matching.

## Baseline and initial observations

- Source revision `b899d9abd5ae024f27b568a0deecf615eace9135`. Linux x64, CPython
  3.12.14, pinned check dependencies, MediaPipe 1.2.3, OpenCV 4.12, local CPU
  pixel library and Debian libgles2 1.7.0-1+b2 in a private library path.
  The initial focused regression set passed 487 tests and six subtests. The
  comparison runner passed four tests including a real tagged export.
- The local set contains 150 development photos and 40 held-out photos, from
  95 and 36 different author credits respectively. No exact digest or author
  credit crosses the split. Files come from Wikimedia Commons with public
  domain, CC0, CC BY or CC BY-SA credit records. No publicity clearance is
  assumed. The sample includes studio, event, street, side-lit, dyed hair,
  beard, glasses, makeup, hand occlusion and group photographs. Some sources
  show signs of previous editing. Four multi-picture JPEGs that the current
  loader identifies as MPO were excluded before benchmarking.
- In the first development examples, the automatic natural proposal predicted
  a 10.48% jaw reduction on one close-up but just 0.77% on another. A portrait
  with both eyes and mouth partly obscured by hands escaped detection. These
  examples motivate checking the actual rendered displacement separately from
  the proposed slider values and from the desktop defaults.
