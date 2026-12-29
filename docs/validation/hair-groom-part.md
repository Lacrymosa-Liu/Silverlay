# Hair texture and scalp-part checks

## Replay

Run from `app` with the [Linux check environment](../BUILD.md), compiled CPU pixels
and the bundled models. The script accepts local files only. Use a new private
folder for every run, outside the checkout.

```sh
QINGYING_GPU=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python -m tests.hair_groom_matrix \
    --edge 1280 --out ../../hair-review /path/to/photos/*.jpg
```

Use `--edge 0` for native resolution and e.g. `--looks groom,part,strong` to limit
the PNGs. Keep the same source bytes, model inputs and render size for each
pair. The tool reads the full file, detects the primary person in the same
way as MCP, protects the other detected faces and renders display sRGB through
`engine.render`. Inspect the full frames and the same 100% crop in both runs.
Match by source SHA-256. RGB hashes refer to decoded 8-bit pixels. The
subpixel statistics come from the float render. No additional grading or
face, shape, dye, or external flyaway settings are requested.

* **Silk** isolates smoothing at 100. **Groom** adds internal strand cleanup
  at 100. **Part** and **lustre** isolate those controls at 85 and 76.
* **Medium** uses silk 58, strands 48, lustre 56 and part 58.
  **Strong** uses 90, 85, 76 and 82. These are explicit controls, separate
  from a content-adaptive automatic recipe.
* Measure inside the same source hair matte after 5×5 erosion, opacity above
  90%. Fine contrast is the standard deviation of L* minus its Gaussian
  average at σ 0.98 px. For bundles use the difference of Gaussian averages
  at σ max(1.4, 1.5s) and max(4, 6.5s), where s is the renderer's face scale.
  Divide by the original in each photo before averaging. Grain, artefacts
  and oversharpening can all raise these ratios. They need visual inspection.

## Baseline b899d9a

Python 3.12.14, OpenCV 4.12.0, NumPy 2.2.6, Linux CPU. A local Debian
libgles2 1.7.0-1+b2 runtime was needed for MediaPipe. The existing studio,
part and lustre tests passed (52). At up to 1280 px on the long edge, all
18 development photographs below had a measured hair interior.

| Control | Fine contrast retained | Bundle contrast retained |
| --- | ---: | ---: |
| Silk | 58.4% | 94.4% |
| Groom | 56.9% | 93.5% |
| Medium | 65.8% | 99.8% |
| Strong | 58.4% | 100.4% |

In the short outdoor cut the stubble and fine tips softened into thick
clumps. The loose dark curls lost their surface texture even at medium.
The red bob retained the wide light band. A separate highlighted short
cut and a curl highlight triggered part fill. These are selected observations.
An independent set was reserved before implementation.

## Development sources

The 12 [Open Images](https://storage.googleapis.com/openimages/web/download_v7.html)
validation JPEGs are the CVDF renditions under [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/).
The remaining six are original NASA Image Library files for
[internal evaluation](https://www.nasa.gov/nasa-brand-center/images-and-media/).
These are existing, potentially graded or retouched photographs. No RAW
assumption, endorsement, permission for advertising, or licence to the
photographs under the project's GPL is implied. Images, masks, landmarks
and photo-specific projects are excluded from Git.

| Image ID | Credit | Source SHA-256 prefix |
| --- | --- | --- |
| [92d4efcf4cd1bb99](https://www.flickr.com/photos/bnsd/13967221329) | Bengt Nyman | 35aa63ae02e2 |
| [2de961da72dfd048](https://www.flickr.com/photos/edo-finelight/2736847120) | Edoardo Costa | e58bba50edb6 |
| [bcbf9efe5bcfcacc](https://www.flickr.com/photos/xtranews/6965881382) | Thomas Rodenbücher | b9688aeb3c76 |
| [9b0ca014dba73713](https://www.flickr.com/photos/wagbe2000/4781817682) | Winston | fb50e4bf833b |
| [11084bb641dd2e3a](https://www.flickr.com/photos/rayand/6921510297) | rayand | c2654579600e |
| [b1a78619c7742b81](https://www.flickr.com/photos/anders-h-foto/21709870334) | Anders Henrikson | 2f0afcfd1b9d |
| [1ccbc3fea331b255](https://www.flickr.com/photos/jameswragg/4688556443) | James Wragg | f5e241af0385 |
| [84d4ec1cbe70ac63](https://www.flickr.com/photos/oracle_images/8052161395) | Oracle PR | 7203cb9c58ed |
| [a3e89e7f9e24b99d](https://www.flickr.com/photos/briangratwicke/8543979791) | Brian Gratwicke | bedb5f6fe4bb |
| [d0fb126ba870cfda](https://www.flickr.com/photos/inclusivesecurity/16219523467) | The Institute for Inclusive Security | 236da428ae0b |
| [a69f8176b85d5a7a](https://www.flickr.com/photos/funkdooby/13938629408) | Funk Dooby | 3d50686e5e21 |
| [7c4a952f2297f7e6](https://www.flickr.com/photos/breakthrough/15033213366) | Breakthrough (human rights group) | 187a9c60669c |
| [jsc2025e078605_alt](https://images.nasa.gov/details/jsc2025e078605_alt) | NASA/Josh Valcarcel | c556944d26b1 |
| [NHQ202009080003](https://images.nasa.gov/details/NHQ202009080003) | NASA/Bill Ingalls | 0154883235e0 |
| [NHQ202009080001](https://images.nasa.gov/details/NHQ202009080001) | NASA/Bill Ingalls | ad5bb28f2b3c |
| [jsc2016e096719](https://images.nasa.gov/details/jsc2016e096719) | NASA/Robert Markowitz | 1cacc647bdae |
| [NHQ202009160003](https://images.nasa.gov/details/NHQ202009160003) | NASA/Bill Ingalls | a65bd851460c |
| [NHQ202009160006](https://images.nasa.gov/details/NHQ202009160006) | NASA/Bill Ingalls | 80cc1e7101a5 |

## Interior grooming pass

The first experiment boosted too much of the fine band. The pre-existing
parallel-strand check caught a mean error of 0.459 L* at a limit of 0.25.
Separate the wider lock band from the fibre residual and condition directional
reconstruction on neighbouring detail. The narrow steps stop growing before
the bundle radius does, since sensor-scale detail remains visible in an export.
Smooth the signed lock relief in both directions around local exposure.
A second failure case was weak short hair developing streaks in grain. The
noise and curvature tests measure recovery against known clean fibres and
independent noise, so sharpening or returning the input cannot pass alone.

The same 18 photographs and controls, with the original part detector, gave
the following per-photo means after rendering through the engine.

| Control | Fine contrast retained | Bundle contrast retained | Mean L* change |
| --- | ---: | ---: | ---: |
| Silk | 87.2% | 113.6% | −0.107 |
| Groom | 84.4% | 112.9% | −0.136 |
| Medium | 89.4% | 111.5% | +0.200 |
| Strong | 85.4% | 117.6% | +0.274 |

The original, isolated lustre and isolated part renders matched the baseline
RGB8 hashes in all 18 cases. The new groom result retained 82.0–87.5% of
fine contrast. Finer waves are visible across the short outdoor cut and the
front of the NASA curls. Strong still looks more styled than medium on coarse
short hair. The isolated groom change is subtle in deep shadow or when the
head occupies only a small part of the frame. The exterior contour and
individual background flyaways are outside this pass.

The groom, studio, lustre ribbons, part and alpha gate suites passed (75).
The new cases cover curved short fibres, projected noise, signed relief,
matte exclusions, flat-colour neutrality, continuous slider onset, arbitrary
tangent direction and the full renderer's tile joins.
