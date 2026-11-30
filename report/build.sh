#!/usr/bin/env bash
# Build report/report.pdf from report/report.md with pandoc and headless Chrome.
# Nothing is fetched from the network. Usage: report/build.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PANDOC="${PANDOC:-/opt/homebrew/bin/pandoc}"
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
STYLE="$(mktemp -t report_style).html"
trap 'rm -f "$STYLE"' EXIT

cat > "$STYLE" <<'CSS'
<style>
@page { size: Letter; margin: 2cm; }
html { font-size: 11pt; }
body { font-family: "Times New Roman", Times, Georgia, serif; line-height: 1.32; color: #000;
       margin: 0; padding: 0; max-width: none; background: #fff; }
header#title-block-header { margin: 0 0 0.6em 0; }
h1.title { font-size: 16pt; margin: 0; text-align: left; }
h2 { font-size: 12.5pt; margin: 0.9em 0 0.3em 0; }
h3 { font-size: 11pt; margin: 0.7em 0 0.2em 0; }
p { margin: 0 0 0.5em 0; text-align: justify; hyphens: auto; }
code { font-family: Menlo, Consolas, monospace; font-size: 9pt; }
table { border-collapse: collapse; margin: 0.4em auto 0.6em auto; font-size: 9.5pt; break-inside: avoid; }
th, td { border-top: 1px solid #999; border-bottom: 1px solid #999; padding: 1px 6px; text-align: left; }
thead th { border-bottom: 1.5px solid #000; }
figure { margin: 0.4em 0 0.6em 0; text-align: center; break-inside: avoid; }
figure img, p img { max-width: 100%; height: auto; }
figcaption { font-size: 9.5pt; text-align: left; margin-top: 0.2em; }
</style>
CSS

"$PANDOC" "$HERE/report.md" --standalone --from markdown --to html5 \
    -V document-css=false -H "$STYLE" --resource-path="$HERE" -o "$HERE/report.html"
"$CHROME" --headless --disable-gpu --no-pdf-header-footer --print-to-pdf="$HERE/report.pdf" "$HERE/report.html" 2>/dev/null
echo "wrote $HERE/report.pdf"
