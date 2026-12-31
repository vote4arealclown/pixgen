"""Command-line interface for pixgen."""

from __future__ import annotations

import argparse
import sys

from . import gallery, service, styles


def _cmd_generate(args: argparse.Namespace) -> None:
    for i in range(args.count):
        seed = args.seed + i if args.seed is not None else None
        print(f"generating {i + 1}/{args.count} (model={args.model}, steps={args.steps}) ...", flush=True)
        entry = service.generate_image(
            args.prompt, seed=seed, steps=args.steps, style=args.style,
            model=args.model, negative_prompt=args.negative,
        )
        print(f"saved {entry.path}  (id={entry.id}, seed={entry.seed})")


def _cmd_styles(_args: argparse.Namespace) -> None:
    for key, suffix in styles.STYLES.items():
        print(f"{key:14s} {suffix}")


def _cmd_refine(args: argparse.Namespace) -> None:
    try:
        gallery.get_entry(args.id)
    except KeyError as exc:
        sys.exit(str(exc))
    print(f"refining {args.id} (strength={args.strength}) ...", flush=True)
    entry = service.refine_image(args.id, args.prompt, seed=args.seed, steps=args.steps, strength=args.strength)
    print(f"saved {entry.path}  (id={entry.id}, seed={entry.seed})")


def _cmd_inpaint(args: argparse.Namespace) -> None:
    try:
        gallery.get_entry(args.id)
    except KeyError as exc:
        sys.exit(str(exc))
    print(f"inpainting {args.id} (steps={args.steps}) ...", flush=True)
    entry = service.inpaint_image(args.id, args.prompt, box=tuple(args.box), seed=args.seed, steps=args.steps)
    print(f"saved {entry.path}  (id={entry.id}, seed={entry.seed})")


def _cmd_upscale(args: argparse.Namespace) -> None:
    try:
        gallery.get_entry(args.id)
    except KeyError as exc:
        sys.exit(str(exc))
    print(f"upscaling {args.id} to 4x (steps={args.steps}; several minutes on CPU) ...", flush=True)
    entry = service.upscale_image(args.id, prompt=args.prompt, seed=args.seed, steps=args.steps)
    print(f"saved {entry.path}  (id={entry.id}, seed={entry.seed})")


def _cmd_list(_args: argparse.Namespace) -> None:
    for e in gallery.list_entries():
        parent = f" (from {e.parent})" if e.parent else ""
        print(f"{e.id}{parent}  {e.created}  {e.prompt}")


def _cmd_status(args: argparse.Namespace) -> None:
    import json
    import urllib.request

    url = f"http://{args.host}:{args.port}/api/status"
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            s = json.load(resp)
    except OSError:
        sys.exit(f"no pixgen server at {url} — start one with: pixgen web")
    print(f"server:  {'busy' if s['busy'] else 'idle'} (up {s['uptime_seconds']}s, {s['memory_mb']} MB RSS)")
    print(f"models:  {', '.join(s['models_loaded']) or 'none loaded yet'}")
    print(f"gallery: {s['gallery_count']} images ({s['gallery_size_mb']} MB)")
    if s["current_job"]:
        j = s["current_job"]
        print(f"running: {j['kind']} — {j['label']} ({j['elapsed_seconds']}s)")
    if s["queue_length"]:
        print(f"queued:  {s['queue_length']} job(s)")
    for j in s["recent_jobs"][:5]:
        print(f"  {j['status']:8s} {j['kind']:9s} {j['label'][:60]}")


def _cmd_web(args: argparse.Namespace) -> None:
    import uvicorn

    print(f"pixgen web interface: http://{args.host}:{args.port}")
    uvicorn.run("pixgen.web:app", host=args.host, port=args.port)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="pixgen",
        description="Local text-to-image tool. Makes 200x200 black & white images from prompts.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate", help="create a new image from a prompt")
    p_gen.add_argument("prompt", help="what to draw")
    p_gen.add_argument("--seed", type=int, default=None, help="random seed (default: random)")
    p_gen.add_argument("--steps", type=int, default=4, help="inference steps (default: 4)")
    p_gen.add_argument("--style", default=None, choices=list(styles.STYLES),
                       help="style preset (see: pixgen styles)")
    p_gen.add_argument("--model", default="lcm", choices=["turbo", "lcm"],
                       help="lcm = detailed (default), supports --negative; turbo = fast")
    p_gen.add_argument("--negative", default=None, help="what to avoid (lcm model only)")
    p_gen.add_argument("--count", type=int, default=1, help="number of variations (default: 1)")
    p_gen.set_defaults(func=_cmd_generate)

    sub.add_parser("styles", help="list the available style presets").set_defaults(func=_cmd_styles)

    p_st = sub.add_parser("status", help="show diagnostics of a running pixgen web server")
    p_st.add_argument("--host", default="127.0.0.1")
    p_st.add_argument("--port", type=int, default=8000)
    p_st.set_defaults(func=_cmd_status)

    p_ref = sub.add_parser("refine", help="make a new variation of an existing image with an extra prompt")
    p_ref.add_argument("id", help="id of the image to refine (see: pixgen list)")
    p_ref.add_argument("prompt", help="additional prompt to steer the variation")
    p_ref.add_argument("--seed", type=int, default=None, help="random seed (default: random)")
    p_ref.add_argument("--steps", type=int, default=2, help="inference steps (default: 2)")
    p_ref.add_argument("--strength", type=float, default=0.6,
                       help="how much to change the source image, 0-1 (default: 0.6)")
    p_ref.set_defaults(func=_cmd_refine)

    p_inp = sub.add_parser("inpaint", help="repaint a region of an existing image with a prompt")
    p_inp.add_argument("id", help="id of the image to edit (see: pixgen list)")
    p_inp.add_argument("prompt", help="what to put in the region")
    p_inp.add_argument("--box", nargs=4, type=float, required=True,
                       metavar=("X", "Y", "W", "H"), help="region as fractions of the image, 0-1")
    p_inp.add_argument("--seed", type=int, default=None, help="random seed (default: random)")
    p_inp.add_argument("--steps", type=int, default=4, help="inference steps (default: 4)")
    p_inp.set_defaults(func=_cmd_inpaint)

    p_up = sub.add_parser("upscale", help="re-render an image at 4x resolution with added detail")
    p_up.add_argument("id", help="id of the image to upscale (see: pixgen list)")
    p_up.add_argument("--prompt", default=None, help="guiding prompt (default: the image's own prompt)")
    p_up.add_argument("--seed", type=int, default=None, help="random seed (default: random)")
    p_up.add_argument("--steps", type=int, default=20, help="inference steps (default: 20)")
    p_up.set_defaults(func=_cmd_upscale)

    sub.add_parser("list", help="list all generated images").set_defaults(func=_cmd_list)

    p_web = sub.add_parser("web", help="start the web interface")
    p_web.add_argument("--host", default="127.0.0.1")
    p_web.add_argument("--port", type=int, default=8000)
    p_web.set_defaults(func=_cmd_web)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
