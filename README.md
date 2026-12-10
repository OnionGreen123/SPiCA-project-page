# SPiCA project page

[Visit the project website](https://oniongreen123.github.io/SPiCA-project-page/)
· [Read the paper](https://arxiv.org/abs/2612.04135)
· [Download BHBench](https://huggingface.co/datasets/SPiCA-Project/SPiCA-benchmark)

Buildless research project page and deterministic, code-rendered 90-second film.
The method implementation lives in the separate [SPiCA repository](https://github.com/OnionGreen123/SPiCA-prerelease).

**BHBench is now publicly available on Hugging Face.**

## Preview

```bash
python -m http.server 8778 --directory docs --bind 127.0.0.1
```

## Project film

The [published film](https://oniongreen123.github.io/SPiCA-project-page/#film)
includes stereo music and English captions. The website serves the selected
90-second, 1280×720, 30 fps cut. To render the visual master locally:

```bash
python -m pip install -r requirements-video.txt
python tools/render_film.py
```

The renderer uses Pillow for typography and time-indexed motion graphics, OpenCV
for source-frame decoding, and FFmpeg for H.264 output. It creates a 1920×1080,
60 fps, 90-second silent MP4, a poster, WebVTT captions, and `storyboard.json` in `qa/`.
For a smaller render use `--width 1280`; for scene checks use `--previews-only`.
Use `--output qa/review.mp4` to render a review copy without replacing published
media. Previews and contact sheets are written to the ignored `qa/` directory.
On systems without Segoe UI or DejaVu Sans, set `SPICA_FONT` and
`SPICA_FONT_BOLD` to installed TTF files. Fonts are not redistributed.

Original source clips and SHA256 identities are in `docs/assets/media-manifest.json`.
Detailed comparisons retain all views; clips repeat at their native rate.
ViDAR and IDM use the bottle-selection case. The ForgeWM comparison uses
`forge006` (leftward source controls, rightward target), selected after visual
review for a stable scene with clear directional contrast.
These are illustrative examples. Main-study percentages come from the manuscript,
not from the displayed clips. No model inference is run by this project.

The film opens on five matched clean/source, SPiCA/source and clean/target
triptychs: 15 videos with one dominant central comparison and four smaller
supporting groups. The title, subtitle and main comparison share a center axis;
all windows are upright, fully visible and separated by clear space. A brief
clean-to-SPiCA overlay and diagonal takeover wipe appear inside the main ViDAR
viewport. Supporting comparisons show hammer arm selection, burger/fries object
selection, desert strafing (`forge006`), and IDM replay. The opening uses robot
rear-camera crops; the later ViDAR and IDM comparisons restore all camera views.

Sections use direct titles: Problem Scope, Methodology, ViDAR, ForgeWM, Robot
Execution and Results. Three animated diagrams explain semantic
response fitting, trajectory refinement with local call derivatives, and RGB
inversion. Source/attack/target comparisons retain a shared playback clock. The
results card pairs the reported counts with live experiment footage. A final
14-second acknowledgment presents thanks, all nine authors, links to arXiv,
code, BHBench, and the project page, followed by seven institutional logos
at the bottom (UC San Diego second). Light wordmarks sit directly on the dark
background; McGill and Penn retain their original shields and white interiors.
It includes an invitation to cite and discuss the work. Logo hashes are checked against
`docs/assets/affiliations/sources.json` before rendering.

Signal dots, feature bars, and trajectory nodes are conceptual illustrations,
not measured tensors or optimization traces. The RGB wipe compares the actual
saved clean and selected inputs. The opening takeover is an editorial composite,
not a new experimental rollout. Source files retain their original pixels and
timing; 60 fps applies to graphics and transitions.

Motion-design references were selected from Hugging Face Daily Papers:
[Seoul World Model 2](https://huggingface.co/papers/2612.05086), especially its
[animated input-to-output explanation](https://seoul-world-model-2.github.io/),
and [ABot-World-0.5](https://huggingface.co/papers/2612.05986), especially its
[footage-led launch film](https://amap-cvlab.github.io/ABot-World/).
These informed presentation only; the renderer and all published footage are
from this project.

## Editing

- Page: `docs/index.html`, `docs/style.css`, `docs/app.js`.
- Evidence figures: `python tools/render_evidence_visuals.py` regenerates the
  benchmark pie and input heatmap using NumPy and Pillow. Counts and original
  input hashes are in `docs/assets/content-provenance.json`; the heatmap uses
  the paper's per-pixel RGB RMS. The default 0–2% detail scale groups values
  at or above 2% in its top color. The full-range view spans 0–100%.
  Measurements and both output hashes are recorded in
  `docs/assets/observation-heatmap.json`.
- Appearance: `docs/theme.js` follows the system theme on first visit, and the
  header toggle remembers a manual light/dark choice. `docs/night.css` styles
  the night edition. Experiment videos and figures stay unchanged; affiliation
  marks use light lettering at night, while the McGill and Penn shields keep
  their original colors and white interiors.
- Affiliations: transparent institutional logos across the page footer, with UC San
  Diego second. Sources and file hashes: `docs/assets/affiliations/sources.json`.
- Film: `tools/render_film.py`; all scenes and captions are defined in code.
- Paper: [Behavioral Hijacking of World Models](https://arxiv.org/abs/2612.04135),
  arXiv:2612.04135. The website citation and film closing card link to this paper.
- Source provenance and media timing: `docs/assets/media-manifest.json`.
- Identity: `docs/assets/spica-mark.svg` is an original, compact sky chart of
  Spica (Alpha Virginis / 角宿一), Theta Virginis, Heze, Porrima, Minelauva,
  Vindemiatrix and Zaniah. The compact J2000 RA/Dec chart is north up and east
  left; Theta is the junction joining Spica, Porrima and Heze. Spica alone uses
  the original four-point star mark. The header, hero, footer, and favicon share
  this motif. Coordinates, connections and source links are recorded in
  `docs/assets/star-chart.json`.
- Easter egg: the small footer star opens a keyboard-accessible music card for
  [SPiCa by tokuP feat. Hatsune Miku](https://karent.jp/album/57).
  The card links to the official release.
- Design references: [ACT3D](https://github.com/large-spatial-model/ACT3D),
  [Nerfies](https://nerfies.github.io/),
  [Diffusion Policy](https://diffusion-policy.cs.columbia.edu/), and
  [3D Diffusion Policy](https://3d-diffusion-policy.github.io/), with the task-oriented
  media presentation of [DreamZero](https://dreamzero0.github.io/).
  Layout and styles here are original; no template code was copied.

The page includes a shared three-video transport, a keyboard-accessible method
walkthrough, a benchmark composition view, separate targeted-ASR/OBDR controls,
and a wipe comparison of the actual saved clean and selected attack PNGs.
The benchmark description and aggregate results follow the manuscript;
[BHBench is publicly available on Hugging Face](https://huggingface.co/datasets/SPiCA-Project/SPiCA-benchmark). No baseline or robustness runner is
included here. See `docs/assets/content-provenance.json` for content and image
provenance. The page features the revised project film and original experiment
media from the selected cases.

GitHub Pages publishes `main:/docs` after every push. The site needs no build
step; `.nojekyll` serves the static files directly. Local previews and QA outputs
are not deployment assets.
