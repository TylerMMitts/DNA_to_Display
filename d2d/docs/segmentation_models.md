# Segmentation models for biological images: a catalogue for d2d

## Cross-domain benchmark (2026-11-28)

Six public datasets with expert masks, 24 images each (STARE 20), run by
`code/session_scripts/segmentation_benchmark.py`; results in
`results/playground/segmentation_benchmark/` (`overview.png`, `scores.csv`, `traits.csv`, `router.csv`).
The router names 5 of 6 image types; a zoo model segments the structure usably in 5 of 6,
the generic recipe alone in 1.

| Image type (dataset) | Router | Best model | Score | Generic recipe | Trait vs truth |
|---|---|---|---|---|---|
| Fluorescence nuclei (BBBC039) | right | Cellpose-SAM | F1 0.92 | 0.02 | count r 0.99 |
| H&E nuclei (TNBC) | right | Cellpose-SAM (HoVer-Net 0.77) | F1 0.81 | 0.28 | count r 0.995 |
| EM mitochondria (EPFL) | right | few-shot DINOv2 | F1 0.51 | 0.00 | count r 0.88 |
| C. elegans, brightfield (BBBC010) | wrong (EM) | generic dark blobs | IoU 0.67 | 0.67 | area r 0.72 |
| Arabidopsis rosettes (GMI) | right | few-shot DINOv2 | IoU 0.52 | 0.01 | area r 0.92 |
| Retinal vessels (STARE) | right | none | IoU 0.11 | 0.11 | fails |

Fixes from this test: SAM returning no mask no longer crashes `segment`; HoVer-Net gets the
colour image (no CLAHE); the few-shot model learns from its references whether a structure is
one piece or many. Open: thin branching structures (vessels) need a dedicated model.

## The zoo in d2d (`d2d/zoo.py`)

How the traits stage uses this catalogue:

1. **Route.** SigLIP2 matches 12 prepared images against 11 image types (11/11 datasets routed correctly, 2026-12-02). The traits agent sees
   the vote and confirms or corrects it (`image_type` in its decision).
2. **Candidates.** These are the installed models listed for that image type and structure,
   plus d2d's generic recipe and the few-shot model.
3. **Score.** Each candidate is scored on the mask-check references (hand annotations, or the
   dataset's own masks). Regions are scored by IoU; instance structures by F1 of the clicked
   points found against the detections that are real. Few-shot is scored by 2-fold
   cross-validation.
4. **Choose.** Among the models within 0.05 of the best score, the one whose count (or region
   area) tracks the references best; r values within 0.02 count as tied and the higher score
   wins. For objects, mean size can come from a second close model whose size r is at least
   0.1 higher (`size_model`): on the roots micro-SAM counts vessels well and root_yolo sizes
   them well. A model replaces the recipe only when it beats `generic` by more than 0.03.
   The choice is stored in the recipe (`recipe['zoo']`), so real and generated
   images are measured with the same model.

Run it by hand with `python -m d2d.zoo check <dataset>`, or with **Compare models** on the
Images & traits page. The result is saved to `results/<dataset>/d2d/traits/zoo_check.json`, and
the traits stage reuses it until a reference changes. `python -m d2d.zoo list` shows what is
installed.

| Model | How it runs | Weights on disk |
|---|---|---|
| generic recipe | built in | - |
| root_yolo (this project) | in d2d's environment | 7 MB (models/feature_segmentation) |
| Cellpose-SAM + CLAHE | in d2d's environment (`--extra segmentation`) | 1.2 GB |
| SAM 2.1 base, centre point | in d2d's environment | 155 MB |
| DINOv2-small few-shot | in d2d's environment | 85 MB |
| SigLIP2 router | in d2d's environment | 1.5 GB |
| micro-SAM 2 (hvit_t_cells) | own environment, `envs/micro_sam` | 278 MB |
| Omnipose (bact_phase_omni) | own environment, `envs/omnipose` | 30 MB |
| HoVer-Net, PanNuke (TIAToolbox) | own environment, `envs/hovernet` | 145 MB |
| SAM 3.1, PlantSeg, MitoNet, CellViT, AIMOS, DL-RootAnatomy | manual step (see `python -m d2d.zoo list`) | - |

Everything is stored under `models/segmentation_zoo/`: weights, the three environments, and
uv's package cache in `.uv-cache/`, hardlinked so torch is stored once. `d2d/__init__.py`
points Hugging Face, Cellpose, torch hub, micro-SAM and TIAToolbox there; nothing goes to the
user profile. The environments run their model in a subprocess, one process per batch of 64
images, through `d2d/zoo_runners/run_<model>.py`.
They are separate because their packages conflict with d2d's environment, not to save space:
micro-SAM, Omnipose and TIAToolbox each pin numpy, tifffile or ncolor versions that d2d can't
share. Two installs needed fixes on Windows:

- **Omnipose:** `dbscan` 1.x has no wheel, so `dbscan==0.0.12` is pinned, along with
  `tifffile<2025` and `ncolor==1.5.3`.
- **micro-SAM 2.0:** it moved to SAM 2 backbones (`micro_sam.v2`).

### First comparison (dataset masks as references, about 28-30 images each)

| Structure | WiDiv | RIL v5 (synthetic) |
|---|---|---|
| Stele (inner region), IoU | few-shot DINOv2 **0.88**, SAM 2.1 0.70, generic 0.50, root_yolo 0.49 | few-shot **0.83**, SAM 2.1 0.66, root_yolo 0.40, generic 0 (recipe has no inner region) |
| Root outline, IoU | generic 0.97 = SAM 2.1 0.97, root_yolo 0.94 | generic 0.97, root_yolo 0.96 |
| Metaxylem vessels, F1 (one to one, objects 30-400 px) | micro-SAM 2 **0.30**, root_yolo 0.19, generic 0.18, Cellpose-SAM 0.00 | not re-run with the corrected scoring |

d2d picks the few-shot model for the stele and micro-SAM 2 for vessels on WiDiv, and keeps its
generic recipe for the outline.

A first version of the vessel score let one large detection claim every reference point inside
it. Under that score Cellpose-SAM came first (F1 0.51), but when measuring it returned a few
regions of thousands of pixels (cortex and stele areas) instead of vessels. The score is now one
to one: each detection matches at most one point. Zoo models also keep only objects inside the
recipe's size range for that structure. Under both rules Cellpose-SAM finds no vessel-sized
objects in these images. The few-shot model is fitted on the same 30
references it is later used with, so its cross-validated score is the honest one.

What kinds of images people could bring to d2d, and which open-source model would segment the
structures they care about. The plan this serves: a router (a vision-language model, or the
traits agent) says what the image is, d2d sends it to the matching specialist, a generalist
covers everything else, and the mask check measures how well each one did on the dataset.

Status column: **tested** = run in d2d on our data (2026-11-28); **verified** = confirmed in a
2025-26 source during this research; **known** = established tool, licence and current state
not re-checked here. Check each licence (code and weights separately) before shipping it.

## 1. Generalists (any image, any structure)

| Model | Prompt | Licence | Status | Fit for d2d |
|---|---|---|---|---|
| SAM 2 / 2.1 (Meta) | points, boxes | Apache-2.0 | **tested** (via Ultralytics) | One point at the root centre gave the stele with median IoU 0.89 on WiDiv (generic recipe 0.50); fails when the point lands in a hole. Good second stage after a router gives points. |
| SAM 3 / 3.1 (Meta, Nov 2025) | text noun phrases ("vessel"), exemplars, points | weights gated on Hugging Face (accept Meta's licence) | verified | The most direct "name it, segment every instance" model. Not tested: needs the licence accepted. |
| BiomedParse (Microsoft, Nature Methods 2025) | text | check repo | verified | Text-prompted, trained on 45 biomedical datasets (radiology, pathology, microscopy). Clinical bias. |
| micro-SAM | points, boxes, automatic | MIT | known | SAM fine-tuned for light and electron microscopy; napari plugin; fine-tunes on a few annotations. |
| nnU-Net | none (trained per task) | Apache-2.0 | known | Not a ready model but the strongest "train from your annotations" baseline for any 2D/3D task. |
| DINOv2 / DINOv3 features + small head | few-shot | Apache-2.0 (v2) | known | Learn a dataset's structures from 10-30 annotated images (the mask-check annotations). |
| Grounded-SAM (Grounding DINO + SAM) | text | Apache-2.0 | known | Open-vocabulary boxes, then SAM masks; weaker on biology than SAM 3. |

## 2. Cells and nuclei (fluorescence, brightfield, phase contrast)

| Images | Model | Licence | Status | Notes |
|---|---|---|---|---|
| Any cells / nuclei, 2D and 3D | **Cellpose-SAM** (cpsam, Cellpose 4) | BSD-3 | **tested**, verified | Generalist; claims above inter-annotator agreement. In tissue cross-sections it finds large cells (vessels) but not reliably (see test). |
| Nuclei, star-convex | StarDist | BSD-3 | known | Fast, very good on nuclei (fluorescence and H&E models). |
| Any cells, embedding-based | InstanSeg | check repo | verified (exists) | Fast and portable; built into QuPath. |
| Cells, detect then SAM | CellSAM (Nature Methods 2025) | check repo | verified | Automatic instance segmentation across imaging types. |
| Multiplexed tissue imaging | Mesmer (DeepCell) | modified Apache (non-commercial weights) | known | Whole-cell and nuclear in tissue. |
| Bacteria (rods, filaments) | Omnipose | BSD-3 | known | Cellpose variant for elongated cells. |
| Bacteria in mother-machine / time-lapse | DeLTA | MIT | known | Tracking too. |
| Yeast | YeaZ, Cellpose cyto | check | known | |
| Organoids | OrganoID, OrgaQuant | check | known | |

## 3. Tissue sections and histology

| Images | Model | Licence | Status | Notes |
|---|---|---|---|---|
| H&E nuclei, classified | HoVer-Net | check repo (code on GitHub) | verified (code public) | Nuclei plus type (tumour, immune, ...). |
| H&E nuclei, ViT | CellViT / CellViT++ | check repo | verified (code public) | State of the art on PanNuke. |
| Tissue / artefact masks on slides | GrandQC | check | known | Tissue vs background, folds, blur. |
| Plant tissue, confocal, cell walls | **PlantSeg** | MIT | verified | 3D cells in plant tissues (ovules, lateral roots); generalises beyond plants. |

## 4. Plant roots

| Images | Model | Licence | Status | Notes |
|---|---|---|---|---|
| Root cross-sections (laser ablation tomography) | our YOLOv8 segmenter (`feature_segmentation_best.pt`) | ours | **tested** | Root, stele, metaxylem. Needs the root cropped to fill the frame (fixed in d2d). Validated on MexMAGIC. |
| Root cross-sections (rice) | DL-RootAnatomy (Faster R-CNN) | check repo | verified | Root, stele, late metaxylem (boxes, not masks). rootanatomy.org. |
| Root cross-sections, all tissues | RootAnalyzer | open (SourceForge) | verified | Classical image processing: cortex, stele, endodermis, metaxylem, aerenchyma by rules. |
| Root cross-sections, few annotations | Qian et al. 2026 (Plant Phenomics), two-stage | check | verified (paper) | Pearl millet and sorghum; low annotation need. |
| Roots in soil / rhizotrons | RootPainter (interactive training), RootSAM (SAM 2.1 fine-tuned), SegRoot | check | verified (RootSAM abstract) | Plain SAM 2.1 struggles; fine-tuning fixes it. |
| Root system scans | RhizoVision Explorer | open | known | Classical; architecture traits. |

## 5. Shoots, leaves, flowers, fruit

| Images | Model | Licence | Status | Notes |
|---|---|---|---|---|
| Rosettes / top-view plants, leaf instances | Mask R-CNN trained on CVPPP (+ synthetic data) | varies | verified (papers) | No single maintained package; CVPPP is the benchmark. |
| Leaves, zero-shot | Leaf-Only-SAM; hierarchical SAM pipelines | check | verified (papers) | SAM plus filters. |
| Whole-plant traits from photos | PlantCV | MPL-2.0 | known | Mostly classical thresholding; well maintained. |
| Herbarium sheets | PlantSAM (detect then SAM) | check | verified (paper) | |
| Plants as 3D point clouds | PSegNet, MRSliceNet | check | verified (papers) | Organ and leaf instances in 3D. |

## 6. Seeds, grain, kernels

| Images | Model | Licence | Status | Notes |
|---|---|---|---|---|
| Seeds on a plain background | GRABSEEDS (in jcvi) | BSD | verified | Size, shape, colour traits; command line. |
| Touching seeds, instances | Mask R-CNN on synthetic seed data (Comms Biol 2020) | check | verified (paper) | Barley, rice, lettuce. |
| Single kernel on light background | d2d generic recipe | ours | **tested** | Outline fits every kernel; no internal structure visible at our resolution. |

## 7. Animals: X-ray, CT, MRI, whole organisms

| Images | Model | Licence | Status | Notes |
|---|---|---|---|---|
| Mouse micro-CT organs + skeleton | AIMOS | released code + models (check) | verified | Brain, lungs, heart, liver, kidneys, spleen, bladder, stomach, intestine, skeleton; few-scan retraining. 3D nnU-Net beats it on thorax. |
| Mouse micro-CT, partial labels | MOSnet (2025) | check | verified (paper) | |
| Human CT / MRI, 100+ structures | TotalSegmentator | Apache-2.0 (some classes need a licence) | known | Human anatomy; a model to adapt, not use directly on mice. |
| Brain MRI any contrast | SynthSeg | Apache-2.0 | known | |
| 2D mouse X-rays (our IMPC data) | none found | - | searched | No dedicated skeleton X-ray segmenter turned up. The route: SAM 3 text prompts ("spine", "femur"), or train nnU-Net on a few annotated X-rays. |
| Pose / keypoints of animals | DeepLabCut, SLEAP | LGPL-3 / BSD-3 | known | Body parts as points, not masks. |
| Zebrafish, C. elegans, Drosophila | Cellpose models, WormPose, species-specific U-Nets | varies | known | Mostly per-lab models. |

## 8. Electron and specialised microscopy

| Images | Model | Licence | Status | Notes |
|---|---|---|---|---|
| Mitochondria in EM (2D/3D) | MitoNet (empanada) | BSD-3 | verified | Generalist mitochondria model; napari plugin. |
| Any EM organelle | micro-SAM EM models, nnU-Net | MIT / Apache | known | |
| Nerve fibres (axon / myelin) | AxonDeepSeg | MIT | known | SEM, TEM and optical models. |
| Pollen, plankton, diatoms | mostly classifiers; SAM for masks | varies | known | Few maintained segmenters. |

## What the d2d test showed (WiDiv and RIL synthetic roots, 58 images, dataset masks as truth)

| Structure | Generic recipe | Specialist, zero-shot | Verdict |
|---|---|---|---|
| Stele | IoU 0.50 (WiDiv) | SAM 2.1, one point at the root centre: median IoU 0.89 (WiDiv), 0.48 (RIL) | Better, but fails where the prepared image had lost the stele (a d2d bug, now fixed) or the point lands in a hole. |
| Metaxylem vessels | 31% found, 13% real | Cellpose-SAM: 33% found, 34% real (WiDiv); 18%/15% (RIL) | Specialist precision is higher, recall is not: Cellpose is built for cells, not vessels in a rendered cross-section. |

### Cellpose-SAM on real and generated MexMAGIC roots (6 held-out lines, one real and one generated image each)

| | Cells found, plain | Cells found, after CLAHE contrast correction |
|---|---|---|
| Real roots | 262 on average; 1-4 on the three bright, washed-out images | **657**; every image segmented (e.g. 1 -> 820) |
| Generated roots (epoch 300) | 158 | 362 |

Cellpose outlines cortex cells well on real laser-ablation images once the contrast is normalised,
so it belongs in the arsenal for cell-level root traits (cortex cell size and count) with CLAHE as a
fixed preprocessing step. Generated roots are blurrier and give about half as many cells: a
limit of the generator's sharpness, not of the segmenter, which any cell-level trait on generated
images would inherit.

### The router (what kind of image is this?), 15 images from 5 datasets

| Router | Correct | Notes |
|---|---|---|
| LFM2-VL-1.6B (generative VLM, CPU bf16, ~20 s/image) | 3 of 15 | Right on mouse X-rays only; called kernels insects (with antennae) and every root a histology section. Qwen3-VL-2B would not fit this machine's memory. |
| SigLIP2-base (image-text matching, GPU, <1 s/image) | 10 of 15 | All X-rays and kernels right; 4 of 6 real roots; synthetic roots mostly missed at very low confidence. A few labelled examples per class would fix that. |
| d2d's own agent (Claude, traits stage) | 5 of 5 datasets | Identified roots (real and synthetic), kernels and mouse X-rays from the overlays, and also judged which measurements were artifacts. |

Small open VLMs are not reliable routers for specialised biological images; the agent already in
the pipeline is, with SigLIP2 as a cheap per-image check.

### A preparation bug found by the test

In 5 of 30 sampled WiDiv and 5 of 30 RIL images, image preparation had erased the stele: keeping
"the largest object" dropped the stele, which a thin white ring separates from the cortex. Fixed
(`imaging.largest_object` now keeps everything the main object encloses); the 10 images
re-prepared with the fix all keep their stele.

Lessons: a zero-shot specialist helps only when the structure matches what it was trained on
(SAM 2: compact objects from a point; Cellpose: cells). For tissue structures the reliable path is
a quick fine-tune from 10-30 annotated images (the mask check's annotations) on Cellpose-SAM, SAM
or nnU-Net, with the mask check scoring each candidate and d2d keeping the best.
