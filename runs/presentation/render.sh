#!/bin/bash
# Build the EC518 deck from runs/presentation/build_pptx.py, render it with LibreOffice, tile the pages.
#   bash runs/presentation/render.sh            # builds runs/presentation/out/deck.pptx + out/render/*.png, sheet*.png
#   bash runs/presentation/render.sh --publish  # also copies the deck and its PDF preview to ~/Desktop
# Every session builds through this one script; nobody edits the .pptx by hand.
set -e
P="$(cd "$(dirname "$0")" && pwd)"
SRC="$P/source/google_deck_2026-12-09_1140.pptx"
OUT="$P/out"
cd "$OUT"
uv run --no-project -q --with python-pptx --with lxml python -I "$P/build_pptx.py" "$SRC" "$P/media/bu_logo.png" "$OUT/deck.pptx"
rm -rf render && mkdir render
/Applications/LibreOffice.app/Contents/MacOS/soffice -env:UserInstallation=file://$OUT/lo_profile --headless --convert-to pdf --outdir render deck.pptx >/dev/null 2>&1
uv run --no-project -q --with pymupdf --with pillow python -I -c "
import pymupdf as fitz
from PIL import Image
d = fitz.open('$OUT/render/deck.pdf'); print('pages', len(d))
ims = []
for i, p in enumerate(d):
    fn = f'$OUT/render/p{i+1:02d}.png'; p.get_pixmap(dpi=96).save(fn); ims.append(fn)
for k in range(0, len(ims), 6):
    W, H = 640, 360; sheet = Image.new('RGB', (W*2+10, (H+10)*3), '#888')
    for j, fn in enumerate(ims[k:k+6]):
        sheet.paste(Image.open(fn).convert('RGB').resize((W, H)), ((j % 2)*(W+10), (j//2)*(H+10)))
    sheet.save(f'$OUT/render/sheet{k//6+1}.png')
" 2>&1 | grep -v -i "mupdf error\|^$" || true
if [ "$1" = "--publish" ]; then
  cp "$OUT/deck.pptx" "$HOME/Desktop/Hsu_Jayakumar_EC518 Final Presentation (BU theme).pptx"
  cp "$OUT/render/deck.pdf" "$HOME/Desktop/Hsu_Jayakumar_EC518 Final Presentation (BU theme) preview.pdf"
  echo "published to ~/Desktop at $(date +%H:%M)"
fi
