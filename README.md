# pixgen

Local text-to-image tool. Give it a prompt, and it creates an image
entirely on your own machine — no cloud APIs, no accounts. Every image it
makes is kept in a local gallery, and any image can be refined with a
follow-up prompt, partially repainted, or upscaled.

## Features

- **Generate** — text prompt to image, with two model options:

  - `lcm` (default): SD v1.5 + LCM-LoRA — more detailed, supports negative
    prompts
  - `turbo`: SD-Turbo — faster, fewer steps
- **Size presets** — square 200x200 masters plus social-media-ready output
  for Instagram (square, portrait, landscape, story) and Facebook (post,
  story, cover). Each preset renders at a latent resolution near the
  model's native 512x512 and saves at the platform's exact dimensions.
- **Color option** — output is black & white by default; pass `--color`
  (or tick the checkbox in the web UI) to keep color.
- **Refine** — make a new variation of any existing image with an extra
  prompt and an adjustable strength (how much to change the source)
- **Inpaint** — repaint a rectangular region of an image with a new prompt
- **Upscale** — re-render an image at 4x resolution with added detail
  (SD x4 upscaler)
- **Style presets** — photograph, pencil sketch, ink drawing, charcoal,
  oil painting, watercolor, pixel art, vintage photo, line art
- **Gallery** — every image is saved to `gallery/` and indexed in
  `gallery/index.json` with its prompt, seed, and parent image
- **Web UI + REST API** — FastAPI backend with a single-page interface;
  generation runs on a background worker with live progress and status

All inference runs on local CPU. First generation downloads the model
weights from Hugging Face (pinned revisions, so outputs are
reproducible); they are cached for later runs.

## Requirements

- Python >= 3.11
- uv (recommended) or pip
- A few GB of disk for the model weights (downloaded on first use)

## Install

```
git clone https://github.com/vote4arealclown/pixgen.git
cd pixgen
uv sync
```

## Usage

### Web interface

```
uv run pixgen web
```

Then open http://127.0.0.1:8000 — the page lists the gallery and exposes
generate / refine / inpaint / upscale with live job progress.

### Command line

```
# create an image (lcm model, 4 steps by default)
uv run pixgen generate "a lighthouse on a cliff"

# Instagram portrait post, in color
uv run pixgen generate "a barn at sunset" --size instagram-portrait --color

# fast model, fixed seed, 3 variations, with a style preset
uv run pixgen generate "an owl" --model turbo --seed 42 --count 3 --style ink-drawing

# negative prompt (lcm model only)
uv run pixgen generate "a forest" --negative "blurry, text"

# list everything in the gallery (shows output dimensions)
uv run pixgen list

# refine an existing image with an extra prompt
uv run pixgen refine 000012 "add fog in the background" --strength 0.6

# repaint a region (x, y, width, height as fractions of the image)
uv run pixgen inpaint 000012 "a full moon" --box 0.6 0.05 0.3 0.3

# upscale an image to 4x with added detail
uv run pixgen upscale 000012

# list style and size presets
uv run pixgen styles
uv run pixgen sizes

# diagnostics of a running web server
uv run pixgen status
```

### Performance options

All compute-heavy commands accept:

- `--dtype bf16` — bfloat16 inference; noticeably faster on CPUs with
  AVX-512 / AMX (recent Intel and AMD). Default `fp32` works everywhere.
- `--threads N` — cap the CPU threads torch uses (default: all cores).
  Useful to keep the machine responsive during a long generation.

### REST API

The web server exposes the API on port 8000:

| Method| Path| Description|
| ---| ---| ---|
| `GET`| `/api/images`| list all gallery entries|
| `GET`| `/api/styles`| list style presets|
| `GET`| `/api/sizes`| list size presets (output + render dimensions)|
| `GET`| `/api/status`| server diagnostics: current job, queue, memory, dtype, loaded models|
| `POST`| `/api/generate`| queue generation (`prompt`, `seed`, `steps`, `style`, `model`, `negative_prompt`, `count`, `size`, `color`)|
| `POST`| `/api/refine/{image_id}`| queue a refinement (`prompt`, `strength`, `seed`, `steps`)|
| `POST`| `/api/inpaint/{image_id}`| queue an inpaint (`prompt`, `box`, `seed`, `steps`)|
| `POST`| `/api/upscale/{image_id}`| queue an upscale (`prompt`, `seed`, `steps`)|
| `GET`| `/api/jobs/{job_id}`| poll a queued job's status and progress|

## Project layout

```
src/pixgen/
  cli.py       argparse CLI: generate / refine / inpaint / upscale / list / sizes / web / status
  engine.py    diffusers pipelines (txt2img, img2img, inpaint, upscaler) on CPU
  service.py   shared operations used by the CLI and the web app
  gallery.py   gallery storage: PNGs plus index.json metadata
  styles.py    style presets appended to prompts
  sizes.py     output size presets (square, Instagram, Facebook)
  web.py       FastAPI app with a background job worker
  static/      single-page web interface
gallery/       every generated image (created at runtime; git-ignored)

```

## Notes

- Prompts are truncated to 75 CLIP tokens (CLIP's limit).
- All pipelines share one set of model weights via `from_pipe`, so the
  model loads into memory once per process.
- Refine and inpaint render at the source image's aspect ratio and save
  at its exact dimensions; color sources produce color results.
- Model weights are pinned to specific Hugging Face revisions
  (see `engine.py`) so upstream changes can't silently alter outputs.
- The web app runs one generation job at a time (FIFO queue) — a single
  CPU can only do one inference anyway.
- Refine requires `steps x strength >= 1` (diffusers needs at least one
  denoising step); the CLI and API reject lower combinations up front.
