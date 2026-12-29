#!/bin/sh
# PAL SLES-53038 only. Silent offscreen run. Verify fight images before comparing timings.
# Vergil 13701-14000, Cerberus 15531-15830. No changes to app or player card.
set -eu
case "${1:-boss}" in
  boss) route=route.txt; last=15830 ;;
  wide) route=wide.txt; last=16880 ;;
  *) echo "Usage: sh profile.sh [boss|wide]" >&2; exit 2 ;;
esac
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
GAME=${GAME:-"$root/data/game"}  # translated game; read only
work=$(mktemp -d "${TMPDIR:-/tmp}/dmc3-profile.XXXXXX")
echo "Profile directory $work"
cd "$work"
cp -R "$root/src" "$root/runtime" .
cp "$here"/boss* .
FLAGS="-std=c++20 -O3 -w -frounding-math -fwrapv -arch arm64 -mmacosx-version-min=14.0 -Iruntime -Isrc -O2 -fobjc-arc"
mkdir -p build
xcrun clang++ $FLAGS -I"$GAME" -c src/vu_blocks.cpp -o build/vu_blocks.o
xcrun clang++ $FLAGS -c boss_tap.cpp -o build/boss_tap.o
xcrun clang++ $FLAGS "-DGAME_DATA=\"$GAME\"" -c boss.mm -o build/boss.o
# No AppKit and no audio framework: the program has no means to open a window or make a sound.
xcrun clang++ -arch arm64 -mmacosx-version-min=14.0 build/vu_blocks.o build/boss_tap.o build/boss.o "$GAME"/gen/*.o -lz \
  -framework Foundation -framework Metal -framework CoreGraphics -framework ImageIO -o build/boss
echo "built $(pwd)/build/boss"
build/boss < "$here/$route" > profile.log
cat profile.log
if grep -Eq 'refused|error' profile.log || ! grep -q "ended at field=$last$" profile.log; then exit 1; fi
if [ "$route" = wide.txt ]; then
  python3 "$here/summarize.py" profile.log > wide.csv
fi
