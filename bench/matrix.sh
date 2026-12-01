#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

size="${1:-L1}"
bench="${BENCH:-bench/out/bench_quant}"
schemes="nvfp4 mxfp4 i4 f8e4m3 f16 bf16 f32"
out_dir="bench/out"
mkdir -p "$out_dir"

grid_file="$out_dir/matrix_grid_$$"
trap 'rm -f "$grid_file"' 0
: > "$grid_file"

# grid: row = in, col = out
for s in $schemes; do
  row=""
  for t in $schemes; do
    log_file="$out_dir/matrix_${s}_${t}.txt"
    echo "== $s -> $t ==" >&2
    "$bench" --medium "$s" "$t" "$size" > "$log_file" 2>&1
    ns_w=$(awk '/summary/{print $7}' "$log_file")
    if [ -z "$ns_w" ]; then
      printf 'missing benchmark summary for %s -> %s in %s\n' "$s" "$t" "$log_file" >&2
      exit 1
    fi
    row="${row}${row:+ }$ns_w"
  done
  echo "$row" >> "$grid_file"
done

# table
printf '# %s median ns/w\n' "$size"
printf '| in \\ out |'
for t in $schemes; do printf ' %s |' "$t"; done
printf '\n|---|'
for t in $schemes; do printf -- '---|'; done
printf '\n'
awk -v schemes="$schemes" '{
  split(schemes, name, " ")
  printf "| %s |", name[NR]
  for (idx = 1; idx <= NF; idx++) printf " %s |", $idx
  printf "\n"
}' "$grid_file"

# plot: heatmap, value per cell
mkdir -p bench/plots
svg_file="bench/plots/matrix_$size.svg"
last_idx=$(($(echo $schemes | wc -w) - 1))
tics=$(echo "$schemes" | awk '{for (idx = 1; idx <= NF; idx++) printf "%s\"%s\" %d", (idx > 1 ? ", " : ""), $idx, idx - 1}')
gnuplot <<GNUPLOT
set terminal svg size 720,600 dynamic font "sans,12" background rgb "white"
set output "$svg_file"
set title "$size median ns/w"
set xlabel "out"
set ylabel "in"
set xtics ($tics) scale 0
set ytics ($tics) scale 0
set xrange [-0.5:$last_idx.5]
set yrange [$last_idx.5:-0.5]
set cblabel "ns/w"
set palette defined (0 "#ffffff", 0.5 "#fdae6b", 1 "#d94801")
unset key
plot "$grid_file" matrix with image pixels title "ns/w", \
     "$grid_file" matrix using 1:2:(sprintf("%.4f", \$3)) with labels font "sans,11" title "value"
GNUPLOT
echo "wrote $svg_file"
