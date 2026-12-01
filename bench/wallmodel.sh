#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

if [ "$#" -eq 0 ]; then
  set -- models/gpt-oss-20b/model-*.safetensors
fi
model_name=$(basename "$(dirname "$1")")
time_file="bench/out/model_time_$$"
error_file="bench/out/model_errors_$$"
chart_file="bench/out/model_chart_$$"
plot_file="bench/out/model_plot_$$"
trap 'rm -f "$time_file" "$error_file" "$chart_file" "$plot_file"' 0
prefix="bench/out/release" # private install: a concurrent `zig build` (Debug) cannot swap the binary
bin="$prefix/bin/quant"

measure_total_ms() {
  type=$1
  threads=$2
  shift 2
  min_s=999999
  total_s=0
  i=0
  while [ "$i" -lt 3 ]; do
    if ! /usr/bin/time -f '%e' -o "$time_file" "$bin" "$@" "$type" "$threads" >/dev/null 2>"$error_file" || [ -s "$error_file" ]; then
      cat "$error_file" >&2
      return 1
    fi
    t=$(cat "$time_file")
    min_s=$(awk -v a="$min_s" -v b="$t" 'BEGIN{print (b<a)?b:a}')
    total_s=$(awk -v a="$total_s" -v b="$t" 'BEGIN{print a+b}')
    i=$((i+1))
    if awk -v t="$total_s" 'BEGIN{exit !(t >= 10)}'; then break; fi
  done
  awk -v s="$min_s" 'BEGIN{printf "%.0f", s*1000}'
}

# build native once
mkdir -p bench/out
zig build -Doptimize=ReleaseFast -Dcpu=native --prefix "$prefix"

# sum shard sizes
file_size=0
for f do
  shard_size=$(stat -c %s "$f")
  file_size=$((file_size + shard_size))
done

printf '# %s, min of up to 3 whole-model runs, 10 s budget per permutation\n' "$model_name"
echo "| out_scheme | 1t | 6t | 12t | file GB/s (6t) |"
echo "|---|---|---|---|---|"
thread_counts="1 2 3 4 6 8 12"
: > "$chart_file"
for type in nvfp4 mxfp4 i4 f8e4m3 f16 bf16 f32; do
  file_rates=""
  for thread_count in $thread_counts; do
    ms=$(measure_total_ms "$type" "$thread_count" "$@")
    file_gb_s=$(awk -v b="$file_size" -v t="$ms" 'BEGIN{if (t > 0) printf "%.1f", b*1e-6/t; else printf "n/a"}')
    file_rates="${file_rates}${file_rates:+, }$file_gb_s"
    case "$thread_count" in
      1) t1=$ms ;;
      6) t6=$ms; file_gb_s_t6=$file_gb_s ;;
      12) t12=$ms ;;
    esac
  done
  printf '| %s | %s ms | %s ms | %s ms | %s |\n' "$type" "$t1" "$t6" "$t12" "$file_gb_s_t6"
  printf '%-6s [%s]\n' "$type" "$file_rates" >> "$chart_file"
done

echo ""
printf '# %s, file GB/s vs threads\n' "$model_name"
echo "threads: $thread_counts"
cat "$chart_file"

# plot: `type [v, ..]` lines -> one gnuplot block per type
mkdir -p bench/plots
svg_file="bench/plots/scaling.svg"
awk -v threads="$thread_counts" '{
  split(threads, thread_count, " ")
  gsub(/[\[\],]/, " ")
  for (idx = 2; idx <= NF; idx++) print thread_count[idx - 1], $idx
  print ""; print ""
}' "$chart_file" > "$plot_file"
types=$(awk '{printf "%s%s", (NR > 1 ? " " : ""), $1}' "$chart_file")
xtics=$(echo "$thread_counts" | awk '{for (idx = 1; idx <= NF; idx++) printf "%s\"%s\" %s", (idx > 1 ? ", " : ""), $idx, $idx}')
gnuplot <<GNUPLOT
set terminal svg size 800,480 dynamic font "sans,12" background rgb "white"
set output "$svg_file"
set title "$model_name, file GB/s vs threads"
set xlabel "threads"
set ylabel "file GB/s"
set xtics ($xtics)
set yrange [0:*]
set grid
set key outside right top
array COLOR[7] = ["#0072b2", "#e69f00", "#009e73", "#d55e00", "#cc79a7", "#56b4e9", "#000000"]
do for [color_idx=1:7] { set linetype color_idx linecolor rgb COLOR[color_idx] }
plot for [type_idx=1:words("$types")] "$plot_file" index (type_idx - 1) using 1:2 with linespoints pt 7 ps 0.6 lw 2 title word("$types", type_idx)
GNUPLOT
echo "wrote $svg_file"
