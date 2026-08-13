# Visual asset prompts

Prompts for an external image-generation tool (DALL-E, Midjourney, Stable
Diffusion, Adobe Firefly, etc.) to produce DECORATIVE/brand assets for this
project — a repo banner and an icon. These are deliberately separate from
`docs/generate_readme_visuals.py` and `docs/evaluate_momentum_extension.py`,
which generate the README's actual DATA charts from live model output —
nothing in this file is data-driven, and none of it belongs in the README's
"Results" sections. Use it for things like a GitHub social-preview image,
a README header, or a presentation title slide.

> **A procedural version of both already exists.** No text-to-image tool is
> available in the environment this was built in, so rather than leave this
> as a prompt only, `docs/generate_brand_assets.py` builds the same creative
> concept directly as vector art (an organic random-walk line over
> Gaussian-blended color washes, in matplotlib) — see `docs/brand/`. It's a
> genuinely different medium from what an AI image generator would produce
> (no paper photograph texture, no painterly brushwork — pure geometric
> line + gradient), not a replacement for actually running these prompts if
> that specific illustrated-photograph look is what you want. Both are
> checked into the repo; use whichever fits.

## Design reasoning

Grounded in the palette and mood already established across every chart in
`docs/images/` (see `docs/generate_readme_visuals.py`'s style block), so a
generated banner sits comfortably next to the real charts rather than
clashing with them:

- **Palette** — warm off-white paper (`#FAFAF8`), near-black ink (`#1C1B1A`),
  and the four regime colors: deep forest green `#1B7A4D` (bull), brick red
  `#B23A2E` (bear), burnt amber `#C9750C` (high volatility), warm slate gray
  `#8A8680` (sideways). Image generators don't parse hex codes reliably from
  text, so the prompts below use descriptive color language instead — use
  the hex values above to color-correct afterward if exact matching matters.
- **Mood** — restrained, editorial, closer to an academic finance journal or
  an Edward Tufte–style statistical figure than a fintech dashboard or a
  stock-photo "trading floor." No glow, no neon, no 3D, no photorealism, no
  generic AI-art tells (glossy gradients, floating UI chrome, cliché bull/
  bear animal imagery, circuit-board/neural-network motifs).
- **Subject** — an abstracted price path, echoing the hero chart
  (`docs/images/hero_price_regimes.png`) without duplicating it: real charts
  stay real charts; this is illustration, and is presented as such.

## Banner (2:1 — GitHub social preview, README header, slide cover)

```
Editorial illustration in the style of a restrained, Edward Tufte–style
statistical figure. A single continuous, hand-inked charcoal line traces an
irregular price-like path — small jagged day-to-day noise riding on larger
sweeping rises and falls, like real market data, not a smooth decorative
curve — moving left to right across a warm off-white, lightly textured
paper background (fine cotton-paper grain, not a digital gradient). Behind
the line, four soft, muted watercolor-wash color bands mark different
stretches of its journey — deep forest green under a calm rise, brick red
under a fall, burnt ochre/amber under a jagged volatile stretch, warm slate
gray under a flat quiet stretch — blending softly into each other at the
edges rather than hard rectangular blocks. No text, no numbers, no axis
lines, no logos, no UI chrome, no glow or neon, no 3D rendering, no
photorealism, no bull or bear animal imagery, no laptops or screens, no
generic circuit-board or neural-network motifs. Calm, precise, quietly
confident — closer to the cover of an economics journal than a fintech
app. Wide 2:1 aspect ratio.
```

GitHub's recommended social-preview size is 1280×640px (exactly 2:1).

## Icon (1:1 — app icon, favicon source, social avatar)

```
A minimal square mark: a single thin charcoal ink line forming a small,
organic zigzag silhouette — like a compressed price path or a heartbeat
line — centered on a warm off-white paper background. Behind the rising
half of the line, a soft muted forest-green wash; behind the falling half,
a soft muted brick-red wash, blending gently where they meet in the
middle. No text, no border, no gradients beyond the two washes, no glow,
no 3D, no photorealism — flat and calm. Should read clearly at small
sizes, like a mark on the spine of an academic journal, not a glossy
app-store icon.
```

## Negative prompt

For tools with a separate negative-prompt field (Stable Diffusion, some
Midjourney/Firefly modes):

```
text, numbers, watermark, logo, UI, dashboard, glow, neon, gradient mesh,
3D render, photorealistic, bull statue, bear animal, laptop, screen,
circuit board, neural network, glossy, corporate stock photo
```

## Tool-specific notes

- **Midjourney** — append `--ar 2:1 --style raw` (banner) or `--ar 1:1
  --style raw` (icon). `--style raw` turns down Midjourney's default
  stylization, which otherwise tends to push toward exactly the glossy,
  over-decorated look this brief is trying to avoid.
- **DALL-E / Firefly** — paste the prompt as-is; both accept the "no X"
  clauses inline rather than needing a separate negative-prompt field.
- **Stable Diffusion** — use the main prompt plus the negative prompt
  above; a photoreal-leaning checkpoint will fight this brief harder than
  an illustration/anime-leaning one.

## Placement

- Banner → already placed at the very top of `README.md`, above the badges,
  separated from the hero *chart* just below it by a horizontal rule so it
  reads as "cover art" rather than another data figure. Also a good fit for
  GitHub repo Settings → Social preview if this is pushed to its own repo.
- Icon → already wired in as `dashboard/app.py`'s `page_icon` (falls back to
  an emoji if `docs/brand/icon.png` doesn't exist, so a fresh clone that
  skips `generate_brand_assets.py` still runs fine). Also usable as the
  repo's GitHub avatar if hosted as its own project.

If you generate a version from the prompts above instead, swap it in at the
same two spots.

Neither is required reading for anyone auditing the pipeline — keep both
out of `docs/images/`, which is reserved for the reproducible data charts
`generate_readme_visuals.py` and `evaluate_momentum_extension.py` produce,
so `git diff` on that folder always means "the model output changed."
