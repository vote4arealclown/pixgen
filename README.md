# pixgen

Local text-to-image tool. Give it a prompt, and it creates a 200x200
black & white image entirely on your own machine — no cloud APIs, no
accounts. Every image it makes is kept in a local gallery, and any image
can be refined with a follow-up prompt, partially repainted, or upscaled.

## Features

- **Generate** — text prompt to a 200x200 grayscale image, with two model
  options:
  - `lcm` (default): SD v1.5 + LCM-LoRA — more detailed, supports negative
    prompts
  - `turbo`: SD-Turbo — faster, fewer steps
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
weights from Hugging Face; they are cached for later runs.

## Requirements

- Python >= 3.11
- [uv](https://docs.astral.sh/uv/) (recommended) or pip
- A few GB of disk for the model weights (downloaded on first use)

## Install

```bash
git clone https://github.com/vote4arealclown/pixgen.git
cd pixgen
uv sync
```

## Usage

### Web interface

```bash
uv run pixgen web
```

Then open http://127.0.0.1:8000 — the page lists the gallery and exposes
generate / refine / inpaint / upscale with live job progress.

### Command line

```bash
# create an image (lcm model, 4 steps by default)
uv run pixgen generate "a lighthouse on a cliff"

# fast model, fixed seed, 3 variations, with a style preset
uv run pixgen generate "an owl" --model turbo --seed 42 --count 3 --style ink-drawing

# negative prompt (lcm model only)
uv run pixgen generate "a forest" --negative "blurry, text"

# list everything in the gallery
uv run pixgen list

# refine an existing image with an extra prompt
uv run pixgen refine 000012 "add fog in the background" --strength 0.6

# repaint a region (x, y, width, height as fractions of the image)
uv run pixgen inpaint 000012 "a full moon" --box 0.6 0.05 0.3 0.3

# upscale an image to 4x with added detail
uv run pixgen upscale 000012

# list style presets
uv run pixgen styles

# diagnostics of a running web server
uv run pixgen status
```

### REST API

The web server exposes the API on port 8000:

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/images` | list all gallery entries |
| `GET` | `/api/styles` | list style presets |
| `GET` | `/api/status` | server diagnostics: current job, queue, memory, loaded models |
| `POST` | `/api/generate` | queue generation (`prompt`, `seed`, `steps`, `style`, `model`, `negative_prompt`, `count`) |
| `POST` | `/api/refine/{image_id}` | queue a refinement (`prompt`, `strength`, `seed`, `steps`) |
| `POST` | `/api/inpaint/{image_id}` | queue an inpaint (`prompt`, `box`, `seed`, `steps`) |
| `POST` | `/api/upscale/{image_id}` | queue an upscale (`prompt`, `seed`, `steps`) |
| `GET` | `/api/jobs/{job_id}` | poll a queued job's status and progress |

## Project layout

```
src/pixgen/
  cli.py       argparse CLI: generate / refine / inpaint / upscale / list / web / status
  engine.py    diffusers pipelines (txt2img, img2img, inpaint, upscaler) on CPU
  service.py   shared operations used by the CLI and the web app
  gallery.py   gallery storage: PNGs plus index.json metadata
  styles.py    style presets appended to prompts
  web.py       FastAPI app with a background job worker
  static/      single-page web interface
gallery/       every generated image (created at runtime; git-ignored)
```

## Notes

- Prompts are truncated to 75 CLIP tokens (CLIP's limit).
- All pipelines share one set of model weights via `from_pipe`, so the
  model loads into memory once per process.
- The web app runs one generation job at a time (FIFO queue) — a single
  CPU can only do one inference anyway.
