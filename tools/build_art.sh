#!/bin/sh
# Rebuild every picture in art/ from docs/design/stitch (the numbers are holes / mirrored cells found by eye).
cd "$(dirname "$0")/.." || exit 1; D=docs/design/stitch
python3 tools/hero_walk.py
python3 tools/enemy_sheet.py $D/enemies-1.jpg enemies-1 - 1190,111
python3 tools/enemy_sheet.py $D/enemies-2.jpg enemies-2 1 636,195 1062,614
python3 tools/enemy_sheet.py $D/enemies-3.jpg enemies-3 - 795,275 899,285
python3 tools/enemy_sheet.py $D/enemies-4.jpg enemies-4 1,6 1258,609 1083,609
python3 tools/enemy_sheet.py $D/enemies-5.jpg enemies-5 3
python3 tools/boss_parts.py 1 2 3 4 5
for i in 1 2 3 4 5; do python3 tools/ground_tile.py $i; python3 tools/enemy_sheet.py $D/props-$i.jpg props-$i; done
python3 tools/ui_sheet.py
python3 tools/stage_parts.py
