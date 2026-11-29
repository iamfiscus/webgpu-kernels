#!/usr/bin/env bash
# Re-records the demo video from docs/media/tapes/*.tape.
#   docs/media/render.sh            # all four segments
#   docs/media/render.sh 2 3        # just some, then re-stitches
#
# Why not let vhs encode? vhs 0.12.0 with Homebrew ffmpeg 9.0.1 prints
# "Creating x.mp4..." and silently never invokes ffmpeg. So vhs only captures
# raw frames (Output <dir>/) and this script composites + encodes them.
set -euo pipefail
cd "$(dirname "$0")/../.."

FPS=30          # must match `Set Framerate` in tapes/_settings.tape
BG=0x1e1e2e     # Catppuccin Mocha base, matches `Set Theme`
PAD=24
speed() { case "$1" in 3-benchmark) echo 3 ;; 4-cloudflare-sandbox) echo 2 ;; *) echo 1 ;; esac; }  # bash 3.2-safe
ALL=(1-local-tests 2-fault-injection 3-benchmark 4-cloudflare-sandbox)

selected=()
if [ $# -eq 0 ]; then selected=("${ALL[@]}"); else
  for n in "$@"; do for s in "${ALL[@]}"; do [[ $s == "$n"-* ]] && selected+=("$s"); done; done
fi

mkdir -p docs/media/clips
for seg in "${selected[@]}"; do
  frames="docs/media/.frames/$seg"
  rm -rf "$frames"
  mkdir -p "$(dirname "$frames")"  # vhs creates only the last path component
  echo "== recording $seg"
  vhs "docs/media/tapes/$seg.tape" >/dev/null
  n=$(ls "$frames"/frame-text-*.png | wc -l | tr -d ' ')
  echo "   $n frames, encoding at $(speed "$seg")x"
  # text layer (rgba) over a solid background, cursor layer on top, then padding.
  ffmpeg -hide_banner -loglevel error -y \
    -framerate "$FPS" -i "$frames/frame-text-%05d.png" \
    -framerate "$FPS" -i "$frames/frame-cursor-%05d.png" \
    -filter_complex "color=c=$BG:s=16x16:r=$FPS[bg];[bg][0]scale2ref[bg2][t];[bg2][t]overlay=shortest=1[a];[a][1]overlay=shortest=1,pad=iw+$((PAD*2)):ih+$((PAD*2)):$PAD:$PAD:color=$BG,setpts=PTS/$(speed "$seg"),fps=$FPS,format=yuv420p" \
    -c:v libx264 -crf 20 -preset medium -movflags +faststart "docs/media/clips/$seg.mp4"
done

echo "== stitching"
list=$(mktemp)
for s in "${ALL[@]}"; do [ -f "docs/media/clips/$s.mp4" ] && echo "file '$PWD/docs/media/clips/$s.mp4'" >> "$list"; done
ffmpeg -hide_banner -loglevel error -y -f concat -safe 0 -i "$list" -c copy -movflags +faststart docs/media/webgpu-kernels-demo.mp4
rm -f "$list"

# README-friendly GIF: half size, 12 fps, 2x faster, palette-optimized.
ffmpeg -hide_banner -loglevel error -y -i docs/media/webgpu-kernels-demo.mp4 \
  -vf "setpts=PTS/2,fps=12,scale=iw/2:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer:bayer_scale=4" \
  docs/media/webgpu-kernels-demo.gif

for f in docs/media/webgpu-kernels-demo.mp4 docs/media/webgpu-kernels-demo.gif; do
  printf '%s  %ss  %s\n' "$f" "$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$f" | cut -d. -f1)" "$(du -h "$f" | cut -f1)"
done
