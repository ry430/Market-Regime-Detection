# site/ — static results showcase (Vercel)

A static, no-build, no-JavaScript-framework page presenting real output
from this project: the same charts embedded in the main `README.md`
(`docs/images/`, `docs/brand/`), copied in here so this directory is
self-contained and deployable on its own.

## Why this exists, and why it isn't the dashboard

The interactive dashboard (`dashboard/app.py`) is a Streamlit app — it
needs a persistent server process with WebSocket support for its
reactivity (widget state, `st.session_state`, live re-runs on every
interaction). Vercel's deployment model is serverless functions
(stateless, ephemeral, short execution windows) and static hosting —
architecturally not a fit for what Streamlit needs, confirmed against the
Streamlit community's own guidance while building this, not assumed.
Trying to force it on would mean shipping something that looks like it
works and then breaks on real interaction.

This page is the honest alternative: real, checked-in output, presented
statically, with zero server-side Python at request time — a good fit for
Vercel specifically because it asks nothing of it beyond "serve these
files." For the actual interactive tool, see the "Run it yourself" section
on the page itself, or `README.md` § Deployment in the project root
(Docker, Streamlit Community Cloud, Render/Railway).

## Deploy to Vercel

**Via the Vercel dashboard:**
1. Push this repository to GitHub (or GitLab/Bitbucket).
2. [vercel.com/new](https://vercel.com/new) → import the repo.
3. Set **Root Directory** to `site` (this project's repo root also
   contains the unrelated Python package — Vercel needs to know to only
   build from this subfolder). Framework preset: "Other" / static — no
   build command, no install command, no output directory override
   needed; `index.html` at the root of this folder is picked up
   automatically.
4. Deploy.

**Via the Vercel CLI**, from inside this directory:
```bash
cd site
vercel
```

## Before deploying

- **Fix the placeholder link.** `index.html`'s header has a `Source &
  setup →` link that currently just jumps to the "Run it yourself" section
  on the same page — intentionally, since this build has no real repo URL
  to point at. Once this lives at an actual GitHub URL, either update that
  link to point there directly, or leave it as-is (it's a genuinely valid
  in-page anchor, not broken — just less useful than a real repo link
  would be).
- **Keep this in sync with the real charts, or don't bother.** The images
  in `site/images/` are copies, not symlinks — regenerating
  `docs/images/`/`docs/brand/` (via `docs/generate_readme_visuals.py` /
  `docs/generate_brand_assets.py`) does NOT automatically update these.
  Re-copy them if the underlying charts change materially; a stale
  illustration is lower-stakes than a stale number, but don't let the two
  drift indefinitely.

## Local preview

No build step — just open `index.html` in a browser, or serve it:
```bash
cd site
python3 -m http.server 8000
# open http://localhost:8000
```
