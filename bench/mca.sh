#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

SCHEMES="nvfp4 mxfp4 i4 f8e4m3 f16 bf16 f32"
TARGETS="x86_64 x86_64_v2 x86_64_v3 x86_64_v4 native"

mode=summary
if [ "${1:-}" = "--full" ]; then
  mode=full
  shift
fi

case "$#" in
  0) pairs=""
     for s in $SCHEMES; do
       for t in $SCHEMES; do
         [ "$s" = "$t" ] || pairs="$pairs $s:$t"
       done
     done ;;
  1) echo "usage: bench/mca.sh [--full] [<scheme> <out_scheme> [cpu ...]]  (default: all pairs, all targets, summary)" >&2
     exit 1 ;;
  *) pairs="$1:$2"
     shift 2 ;;
esac
[ "$#" -eq 0 ] && set -- $TARGETS

# order cpus: native last
cpus=""
has_native=0
for cpu do
  case "$cpu" in
    native) has_native=1 ;;
    *)      cpus="$cpus $cpu" ;;
  esac
done
[ "$has_native" -eq 1 ] && cpus="$cpus native"

isa_name() {
  case "$1" in
    x86_64)     echo "SSE2" ;;
    x86_64_v2)  echo "SSE4.2" ;;
    x86_64_v3)  echo "AVX2+F16C" ;;
    x86_64_v4)  echo "AVX-512" ;;
    native)     echo "znver4" ;;
    *)          echo "$1" ;;
  esac
}

target_name() {
  case "$1" in
    x86_64) echo "x86_64_v1" ;;
    *)      echo "$1" ;;
  esac
}

mkdir -p bench/out
work_dir=$(mktemp -d bench/out/mca_XXXXXX)
trap 'rm -rf "$work_dir"' 0

# one (pair, cpu) -> one row in `$5`: in|out|target|isa|class|weights|insts|cyc/batch
mcaRow() {
  scheme=$1
  out_scheme=$2
  cpu=$3
  root_file=$4
  row_file=$5
  asm_file="$row_file.s"
  zig build-obj -OReleaseFast -mcpu="$cpu" -fno-lto -fno-emit-bin -femit-asm="$asm_file" \
    --dep quant -Mroot="$root_file" -Mquant=src/quant.zig
  mca_cpu=native # codegen varies per `cpu`, scheduling model fixed to host

  # trace = `mcaKernel` with loops unrolled by trip count and calls inlined -> llvm-mca
  python3 -I - "$asm_file" "$scheme" "$out_scheme" "$(target_name "$cpu")" "$(isa_name "$cpu")" "$mca_cpu" > "$row_file" <<'EOF'
import sys, re, subprocess
FUNC = re.compile(r'^([A-Za-z_][\w.$]*):\s*$')
LABEL = re.compile(r'^(\.LBB\d+_\d+):')
JUMP = re.compile(r'^\s+(j\w+)\s+(\.LBB\d+_\d+)')
CALL = re.compile(r'^\s+call\s+([\w.$]+)')
CMP = re.compile(r'^\s+cmp\s+(\w+), (-?\d+)$')
STEP = re.compile(r'^\s+(add|sub|inc|dec)\s+(\w+)(?:, (-?\d+))?$')
INSTRUCTION = re.compile(r'^\s+[a-z]')
DIRECTIVE = re.compile(r'^\s*(\.(loc|cfi_|p2align|file|type|size)|#|$)|^\.L(tmp|func)\w*:')
FRAME = re.compile(r'^\s+(push|pop|vzeroupper|ret)\b|^\s+(mov\s+rbp, rsp|and\s+rsp|sub\s+rsp|lea\s+rsp)')
ITERATION_COUNT = 100
EXPAND_MAX = 10000
asm_path, scheme, out_scheme, target, isa, mca_cpu = sys.argv[1:7]
lines = open(asm_path).read().splitlines()

# map symbols
body_of, func = {}, None
for line in lines:
    if m := FUNC.match(line):
        func = m.group(1)
        body_of[func] = []
    elif func is not None:
        body_of[func].append(line)
symbol = lambda name: next(k for k in body_of if k.endswith('.' + name))
weight_count = int(re.search(r'\.(?:long|quad)\s+(\d+)', '\n'.join(body_of[symbol('mca_weight_count')])).group(1))
kind_class = re.search(r'\.asci[iz]\s+"([^"]+)"', '\n'.join(body_of[symbol('mca_class')])).group(1)
blocks_per_batch = int(re.search(r'\.(?:long|quad)\s+(\d+)', '\n'.join(body_of[symbol('mca_blocks_per_batch')])).group(1))
kernel = symbol('mcaKernel')

# counter: `add r, step; cmp r, limit; jne`, counting from 0
def tripCount(body):
    cmp = next((m for l in reversed(body) if (m := CMP.match(l))), None)
    if cmp is None:
        return None
    for l in reversed(body):
        m = STEP.match(l)
        if not m or m.group(2) != cmp.group(1):
            continue
        step = {'inc': 1, 'dec': -1}.get(m.group(1)) or int(m.group(3)) * (1 if m.group(1) == 'add' else -1)
        return int(cmp.group(2)) // step
    return None

# loops: innermost first, body repeated by trip count; calls: callee trace spliced
pending = [(kernel, None)]
trace_of = {}
notes = set()
for _ in range(EXPAND_MAX):
    if not pending:
        break
    func_name, _parent = pending[-1]
    seq = [l for l in body_of[func_name] if not DIRECTIVE.match(l)]
    callees = [m.group(1) for l in seq if (m := CALL.match(l)) and m.group(1) not in trace_of and m.group(1) in body_of]
    if callees:
        pending.append((callees[0], func_name))
        continue
    pending.pop()
    for _ in range(EXPAND_MAX):
        label_idx = {m.group(1): i for i, l in enumerate(seq) if (m := LABEL.match(l))}
        loops = [(label_idx[m.group(2)], i) for i, l in enumerate(seq) if (m := JUMP.match(l)) and label_idx.get(m.group(2), i) < i]
        if not loops:
            break
        begin_idx, end_idx = min(loops, key=lambda l: l[1] - l[0])
        body = seq[begin_idx + 1:end_idx]
        trip = tripCount(body)
        if trip is None or trip <= 0:
            trip = blocks_per_batch # single batch: loops over `BLOCKS_PER_BATCH`
            notes.add(f'trip={blocks_per_batch}')
        seq = seq[:begin_idx] + body * trip + seq[end_idx + 1:]
    trace = []
    for l in seq:
        if (m := CALL.match(l)) and m.group(1) not in body_of:
            notes.add(m.group(1)) # libcall: body unknown, call counted as 1 inst
            trace.append(l)
        elif m := CALL.match(l):
            trace += trace_of[m.group(1)]
        elif INSTRUCTION.match(l) and not JUMP.match(l) and not FRAME.match(l):
            trace.append(l)
    trace_of[func_name] = trace
trace = trace_of[kernel]

# run mca
src = '.intel_syntax noprefix\n' + '\n'.join(trace) + '\n'
run = subprocess.run(['llvm-mca', f'-mcpu={mca_cpu}', f'-iterations={ITERATION_COUNT}', '-'], input=src, capture_output=True, text=True)
if run.returncode != 0:
    sys.exit(f'llvm-mca failed on {scheme} -> {out_scheme} {target}: {run.stderr.strip()}')
cyc_batch = float(re.search(r'Total Cycles:\s+([\d.]+)', run.stdout).group(1)) / ITERATION_COUNT
print(f'{scheme}|{out_scheme}|{target}|{isa}|{kind_class}|{weight_count}|{len(trace)}|{cyc_batch:.2f}|{",".join(sorted(notes)) or "-"}')
EOF
}

rows_all="$work_dir/rows_all"
: > "$rows_all"
for pair in $pairs; do
  scheme=${pair%%:*}
  out_scheme=${pair#*:}
  echo "== $scheme -> $out_scheme ==" >&2

  # single batch driver: comptime weight count -> no outer loop
  root_file="$work_dir/root_${scheme}_${out_scheme}.zig"
  cat > "$root_file" <<EOF
const quant = @import("quant");
const types = quant.types;
const IN: types.Scheme = .$scheme;
const OUT: types.Scheme = .$out_scheme;

// batch shape: mirror quant.chunk
const OUT_RECIPE = types.Scheme.RECIPE.get(OUT);
const WEIGHTS_PER_BLOCK: usize = if (OUT_RECIPE.scale == null) IN.Block() else @max(IN.Block(), OUT.Block());
const SCALES_PER_BLOCK: usize = if (OUT_RECIPE.scale == null) 1 else OUT.ScalesPerBlock(WEIGHTS_PER_BLOCK);
const BLOCKS_PER_BATCH: usize = if (OUT_RECIPE.scale != null) @min(8, @max(1, 16 / SCALES_PER_BLOCK)) else 1;
const WEIGHT_COUNT: usize = WEIGHTS_PER_BLOCK * BLOCKS_PER_BATCH;

// class: out weight kind + scale presence
const CLASS = @tagName(types.Dtype.RECIPE.get(OUT_RECIPE.weight).kind) ++ (if (OUT_RECIPE.scale == null) "" else "+scaled");

export const mca_weight_count: u32 = WEIGHT_COUNT;
export const mca_blocks_per_batch: u32 = BLOCKS_PER_BATCH;
export const mca_class: [CLASS.len]u8 = CLASS.*;
export fn mcaKernel(weights: [*]const u8, scales: [*]const u8, global_scale: f32, out_w: [*]u8, out_s: [*]u8) callconv(.c) void {
    _ = @call(.always_inline, quant.Quantization, .{ IN, OUT, quant.Input{
        .weights = weights[0..IN.WeightsSize(WEIGHT_COUNT)],
        .scales = scales[0..IN.ScalesBytes(WEIGHT_COUNT)],
        .midpoint = &.{},
        .global_scale = global_scale,
    }, out_w[0..OUT.WeightsSize(WEIGHT_COUNT)], out_s[0..OUT.ScalesBytes(WEIGHT_COUNT)] });
}
EOF

  # cpus in parallel, rows kept in cpu order
  pids=""
  for cpu in $cpus; do
    mcaRow "$scheme" "$out_scheme" "$cpu" "$root_file" "$work_dir/row_$cpu" &
    pids="$pids $!"
  done
  failed=0
  for pid in $pids; do wait "$pid" || failed=1; done
  [ "$failed" -eq 0 ] || exit 1
  for cpu in $cpus; do cat "$work_dir/row_$cpu" >> "$rows_all"; done
done

# cyc/w = cyc/batch / weights; summary cell = geomean over pairs of the class
python3 -I - "$rows_all" "$mode" <<'EOF'
import sys, math
rows = [line.strip().split('|') for line in open(sys.argv[1])]
mode = sys.argv[2]
cyc_w = lambda r: float(r[7]) / int(r[5])
print('# llvm-mca cyc/w: one batch, loops unrolled, calls inlined, scheduling model: host')
if mode == 'full':
    print('| in | out | target | ISA | class | weights/batch | insts/batch | cyc/batch | notes | cyc/w |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for r in rows:
        print('| ' + ' | '.join(r) + f' | {cyc_w(r):.3f} |')
    sys.exit()
geomean = lambda values: math.exp(sum(map(math.log, values)) / len(values))
targets = list(dict.fromkeys(r[2] for r in rows))
isa_of = {r[2]: r[3] for r in rows}
classes = list(dict.fromkeys(r[4] for r in rows))
cell = lambda t, c: [r for r in rows if r[2] == t and r[4] == c]
mark = lambda cell_rows: '*' if any(r[8] != '-' for r in cell_rows) else ''
print('| target | ISA | ' + ' | '.join(classes) + ' |')
print('|---|---|' + '---|' * len(classes))
for t in targets:
    print(f'| {t} | {isa_of[t]} | ' + ' | '.join(f'{geomean([cyc_w(r) for r in cell(t, c)]):.3f}{mark(cell(t, c))}' for c in classes) + ' |')
notes = sorted({note for r in rows if r[8] != '-' for note in r[8].split(',')})
if notes:
    print(f'\n`*` estimate: {", ".join(notes)} (libcall = 1 inst, trip=N = loop counter not parsed, `BLOCKS_PER_BATCH` used)')
EOF
