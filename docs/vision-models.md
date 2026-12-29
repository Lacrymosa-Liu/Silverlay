# Local portrait models

Keep the current semantic maps as the baseline. Test one additional weight, MODNet, for the boundary between a person and the background. This is a screening protocol. It makes no claim about image quality or release readiness.

## Selection

Candidates must run locally from published weights, require no training, expose a useful signal beyond the current maps, and have terms that permit commercial redistribution. Check the weight license separately from the code license.

| Candidate | Evidence and scope | Decision for this test |
| --- | --- | --- |
| MediaPipe [Selfie Multiclass](../app/qingying/models/selfie_multiclass_manifest.json) and [Hair](../app/qingying/models/hair_segmenter_manifest.json) | The [Google model card](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20Multiclass%20Segmentation.pdf) covers background, hair, body skin, face skin, clothing and other items. The [hair model](https://huggingface.co/litert-community/MediaPipe-ImageSegmenter-Hair) supplies a second hair estimate. Both use Apache-2.0. | Keep the bundled models. The [maintainer](https://github.com/google-ai-edge/mediapipe/issues/6243) confirmed that the 512-pixel multiclass variant in the card was unavailable in the open release. |
| [MODNet](https://github.com/ZHKKKe/MODNet#license) and [Xenova ONNX export](https://huggingface.co/Xenova/modnet) | The upstream license explicitly covers models. Both sources specify Apache-2.0. Output is a single foreground alpha for the whole portrait. | Evaluate outer edges only. Alpha cannot identify individual people or separate hair from skin and clothes inside the silhouette. |
| [yakhyo face parsing](https://github.com/yakhyo/face-parsing#license) | The authors flag the research-only [CelebAMask-HQ dataset](https://github.com/switchablenorms/CelebAMask-HQ#celebamask-hq-dataset-downloads) for the released weights. | Defer until commercial redistribution of those weights is clear. MIT covers the code. |
| [FASHN Human Parser](https://huggingface.co/fashn-ai/fashn-human-parser#license) | The model inherits the [SegFormer license, section 3](https://github.com/NVlabs/SegFormer/blob/master/LICENSE), which restricts use to research or evaluation. | Exclude from the distributable build. |

## Reproduce the candidate

1. Fetch the [pinned FP32 ONNX file](https://huggingface.co/Xenova/modnet/resolve/fa2fa546052fba4c08921230a26cc69a333fca12/onnx/model.onnx) separately. Check [file metadata](https://huggingface.co/Xenova/modnet/blob/fa2fa546052fba4c08921230a26cc69a333fca12/onnx/model.onnx) before loading. Expect 25,888,640 bytes and SHA-256 `07c308cf0fc7e6e8b2065a12ed7fc07e1de8febb7dc7839d7b7f15dd66584df9`.
2. Follow the [export preprocessing settings](https://huggingface.co/Xenova/modnet/blob/fa2fa546052fba4c08921230a26cc69a333fca12/preprocessor_config.json). Orient the RGB image, scale the short side to 512, round the long side down to a multiple of 32, and use bilinear resizing. Feed `input` as float32 `1 × 3 × H × W` with values `RGB / 127.5 - 1`. Read `output` as one alpha plane. Check finite values and range, then resize the plane back to the oriented image coordinates.
3. Test the original dynamic graph on OpenCV DNN and ONNX Runtime CPU using the same tensor. Set two CPU threads, warm up once per image, then time three forward passes. Record versions, load failures and per-image medians. If testing a fixed graph, specialize `batch_size=1`, `height=768`, `width=512` via ONNX Runtime with `ORT_ENABLE_BASIC` on 2:3 portraits. Report that conversion separately and check both real inputs and flat colors for numerical differences.
4. Compare baseline and candidate at matched settings. Inspect translucent edges, curls, flyaways, accessories, overlapping people and background lines at native scale. Use the existing [flyaway marks and protected regions](validation/flyaways/README.md) for editing regressions. These marks do not provide ground-truth alpha. Reserve the holdout until tuning ends.

Keep the optional weight outside the application during evaluation. For redistribution, include the [Apache-2.0 terms](https://www.apache.org/licenses/LICENSE-2.0#redistribution), retain applicable notices, document changes and record the exact artifact in the model manifest.

## Compatibility run, Windows CPU

Run the [standalone probe](validation/probe_modnet.py) in a disposable Python 3.12 environment with the app's NumPy, Pillow and OpenCV packages plus onnxruntime 1.32.0. Supply a local weights path and a fresh output directory outside this checkout. The photo directory contains a development-only sources.json with a name (without extension), SHA-256 in sha256, author, source and license for each JPEG. The script never downloads weights or photographs.

```text
python docs/validation/probe_modnet.py --model WEIGHTS --photos QA_DIR --out RESULTS --fixed-opencv 768 512
```

On five licensed 2:3 development photos, dynamic ONNX Runtime CPU returned finite, bounded alpha for all five. Median forward time across 15 calls was 402 ms in the initial two-thread run, excluding decode, preprocessing, resize back to the source, graph loading and warmup. The dynamic ONNX failed to load in OpenCV 4.12.0 at Concat_283. In a separate fixed-shape comparison the two paths agreed closely on these photos but differed by up to 1.0 on constant controls. Two overlapping people still share one foreground. Keep this candidate out of automatic edits and the runtime distribution. A numeric compatibility check does not establish better retouching.


## Edge inspection on development portraits

The second pass compared Silverlay's existing conservative global hair weight with its pixelwise minimum against the MODNet foreground alpha. This is a test of the legacy global finish only. It does not measure the instance-aware silk or flyaway reconstruction.

At 1024 × 1536, with global smoothing at 90, the number of pixels changing by more than 1/255 in any channel between those two versions was 28, 193, 0, 0 and 371 on images 02, 03, 07, 09 and 15 respectively. Three-by-three spot checks used 512 × 768 coordinates from the upper left.

- On 02 the alpha was .563 on a fine curved strand at (415,421) and .006 on adjacent background at (424,421). The legacy hair weight was zero at both locations. A minimum cannot recover that strand.
- On 03 the hair weight at (479,430) fell from .828 to .191 on a visible dark curl. With hair depth at 85 the local edit fell from 10.54 to 2.41 RGB codes.
- On 15 a windblown lock had .861 alpha at (401,505), but the weight at its end (393,565) fell from .163 to zero after applying the cap.

These are selected examples without ground-truth alpha. Keep the foreground estimate out of the automatic path. A future candidate generator could test local line contrast and continuity separately. See [development photo credits](validation/shared-vision.md#development-photo-credits).
