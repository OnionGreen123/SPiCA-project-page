# SPiCA project page

[Visit the project website](https://oniongreen123.github.io/SPiCA-project-page/)

Buildless research project page and deterministic, code-rendered 64-second film.
The method implementation lives in the separate [SPiCA repository](https://github.com/OnionGreen123/SPiCA-prerelease).

## Preview

```bash
python -m http.server 8778 --directory docs --bind 127.0.0.1
```

## Render the film

```bash
python -m pip install -r requirements-video.txt
python tools/render_film.py
```

The renderer uses Pillow for typography and time-indexed motion graphics, OpenCV
for source-frame decoding, and FFmpeg for H.264 output. It creates a 1920×1080,
30 fps, 64-second MP4, a poster, WebVTT captions, and `storyboard.json`.
For a smaller render use `--width 1280`; for scene checks use `--previews-only`.
On systems without Segoe UI or DejaVu Sans, set `SPICA_FONT` and
`SPICA_FONT_BOLD` to installed TTF files. Fonts are not redistributed.

Original source clips and SHA256 identities are in `docs/assets/media-manifest.json`.
All views are retained; clips repeat at their native rate within the film.
ViDAR and IDM use the bottle-selection case, while ForgeWM uses `forge001`.
These are illustrative examples. Main-study percentages come from the manuscript,
not from the displayed clips. No model inference is run by this project.

## Editing

- Page: `docs/index.html`, `docs/style.css`, `docs/app.js`.
- Appearance: `docs/theme.js` follows the system theme on first visit, and the
  header toggle remembers a manual light/dark choice. `docs/night.css` styles
  the night edition. Experiment videos and figures stay unchanged; affiliation
  marks use light lettering at night, while the McGill and Penn shields keep
  their original colors and white interiors.
- Affiliations: transparent institutional logos across the page footer, with UC San
  Diego second. Sources and file hashes: `docs/assets/affiliations/sources.json`.
- Film: `tools/render_film.py`; all scenes and captions are defined in code.
- arXiv: replace the explicit “Coming soon” placeholder when a real URL exists.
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
  It links to the official release/audio; no song audio, lyrics, or artwork is bundled.
- Design references: [ACT3D](https://github.com/large-spatial-model/ACT3D),
  [Nerfies](https://nerfies.github.io/),
  [Diffusion Policy](https://diffusion-policy.cs.columbia.edu/), and
  [3D Diffusion Policy](https://3d-diffusion-policy.github.io/), with the task-oriented
  media presentation of [DreamZero](https://dreamzero0.github.io/).
  Layout and styles here are original; no template code was copied.

The page includes a shared three-video transport, a keyboard-accessible method
walkthrough, a benchmark composition view, separate targeted-ASR/OBDR controls,
and a wipe comparison of the actual saved clean and selected attack PNGs.
The benchmark description and aggregate results follow the manuscript; data
release remains separate on Hugging Face. No baseline or robustness runner is
included here. See `docs/assets/content-provenance.json` for content and image
provenance. The page retains the original silent film and original video files.

GitHub Pages publishes `main:/docs` after every push. The site needs no build
step; `.nojekyll` serves the static files directly. Local previews and QA outputs
are not deployment assets.
