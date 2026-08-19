// config.js
// ---------
// Set this to your deployed Railway API's base URL (no trailing slash) to
// enable live pipeline runs. Left empty, the dashboard runs entirely off
// the embedded snapshot in demo-data.js -- still fully real data (an actual
// run of this repo's pipeline), just not re-computed on demand.
//
// On Vercel, prefer setting this via an environment variable instead of
// editing this file directly: add API_BASE_URL in the Vercel project
// settings, and change the line below to read it at build time if you
// introduce a build step later. For a zero-build static deploy (the
// default here), editing this file before deploying is the simplest path.
//
// NOTE: assigned directly to `window` (not `const`) because classic
// <script> top-level `const`/`let` bindings do NOT become `window`
// properties in browsers, and app.js reads this as `window.API_BASE_URL`.
window.API_BASE_URL = ""; // e.g. "https://lob-alpha-api.up.railway.app"
