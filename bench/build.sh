#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p out

zig cc -O3 -march=native -fno-lto -DNDEBUG -c llama_nvfp4.c -o out/llama_nvfp4.o
zig cc -O3 -march=native -fno-lto -DNDEBUG -c llama_mxfp4.c -o out/llama_mxfp4.o
zig cc -O3 -march=native -fno-lto -DNDEBUG -c llama_quant_nvfp4.c -o out/llama_quant_nvfp4.o
zig cc -O3 -march=native -fno-lto -DNDEBUG -c llama_quant_mxfp4.c -o out/llama_quant_mxfp4.o

zig build-exe -femit-bin=out/bench_llama -OReleaseFast -mcpu=native -fno-lto -lc out/llama_nvfp4.o out/llama_mxfp4.o --dep quant -Mroot=bench_llama.zig -Mquant=../src/quant.zig

zig build-exe -femit-bin=out/bench_llama_quant -OReleaseFast -mcpu=native -fno-lto -lc out/llama_quant_nvfp4.o out/llama_quant_mxfp4.o out/llama_nvfp4.o out/llama_mxfp4.o --dep quant -Mroot=bench_llama_quant.zig -Mquant=../src/quant.zig

zig build-exe -femit-bin=out/bench_quant -OReleaseFast -mcpu=native -fno-lto --dep quant -Mroot=bench_quant.zig -Mquant=../src/quant.zig
