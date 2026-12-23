#!/usr/bin/env sh
# Rebuild cleave/web/static/css/tailwind.css after changing classes in the templates.
# Needs Node; the app itself does not.
set -eu
cd "$(dirname "$0")/.."
npx -y tailwindcss@3.4.19 \
  -i cleave/web/static/css/tailwind.input.css \
  -o cleave/web/static/css/tailwind.css \
  --content './cleave/web/{templates/**/*.html,static/js/!(htmx.min).js}' \
  --minify
