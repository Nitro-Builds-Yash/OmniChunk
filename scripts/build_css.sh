#!/usr/bin/env sh
# Rebuild cleave/static/tailwind.css after changing classes in the templates.
# Tailwind used to load from cdn.tailwindcss.com on every page view, which ran
# third-party code inside the app; the compiled stylesheet is served locally
# instead. Needs Node only here, at build time; the app itself never uses it.
set -eu
cd "$(dirname "$0")/.."
npx -y tailwindcss@3.4.19 \
  -i scripts/tailwind.input.css \
  -o cleave/static/tailwind.css \
  --content './cleave/templates/**/*.html' \
  --minify
