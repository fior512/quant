const std = @import("std");
const harness = @import("harness.zig");
const generic = @import("generic.zig");

const ALIGN: std.mem.Alignment = .fromByteUnits(generic.CACHE_LINE_SIZE);

// llama.cpp block_nvfp4: 64 weights, 36 B
//   d[s]          e4m3 of w[16s..16s+15]
//   qs[8s + idx]  [w(16s + 8 + idx) << 4 | w(16s + idx)]
const BlockNvfp4 = extern struct { d: [4]u8, qs: [32]u8 };
// llama.cpp block_mxfp4: 32 weights, 17 B
//   e        e8m0 of w[0..31]
//   qs[idx]  [w(16 + idx) << 4 | w(idx)]
const BlockMxfp4 = extern struct { e: u8, qs: [16]u8 };

extern fn quantize_row_nvfp4_ref(in: [*]const f32, blocks: [*]BlockNvfp4, weight_count: i64) void;
extern fn quantize_row_mxfp4_ref(in: [*]const f32, blocks: [*]BlockMxfp4, weight_count: i64) void;
extern fn dequantize_row_nvfp4(blocks: [*]const BlockNvfp4, out: [*]f32, weight_count: i64) void;
extern fn dequantize_row_mxfp4(blocks: [*]const BlockMxfp4, out: [*]f32, weight_count: i64) void;

const LlamaNvfp4QuantKernel = struct {
    pub const SCHEME: generic.Scheme = .f32;
    pub const OUTPUT: generic.Scheme = .nvfp4;

    in: []const f32,
    blocks: []BlockNvfp4,

    pub fn Prepare(allocator: std.mem.Allocator, logical: *const harness.Logical) !LlamaNvfp4QuantKernel {
        const in: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, logical.weights));
        const blocks = try allocator.alignedAlloc(BlockNvfp4, ALIGN, logical.weight_count / 64);
        try verifyNvfp4(allocator, blocks);
        return .{ .in = in, .blocks = blocks };
    }

    pub noinline fn Run(kernel: *const LlamaNvfp4QuantKernel, out: []u8, out_s: []u8) void {
        _ = out;
        _ = out_s;
        quantize_row_nvfp4_ref(kernel.in.ptr, kernel.blocks.ptr, @intCast(kernel.in.len));
    }
};

const LlamaMxfp4QuantKernel = struct {
    pub const SCHEME: generic.Scheme = .f32;
    pub const OUTPUT: generic.Scheme = .mxfp4;

    in: []const f32,
    blocks: []BlockMxfp4,

    pub fn Prepare(allocator: std.mem.Allocator, logical: *const harness.Logical) !LlamaMxfp4QuantKernel {
        const in: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, logical.weights));
        const blocks = try allocator.alignedAlloc(BlockMxfp4, ALIGN, logical.weight_count / 32);
        try verifyMxfp4(allocator, blocks);
        return .{ .in = in, .blocks = blocks };
    }

    pub noinline fn Run(kernel: *const LlamaMxfp4QuantKernel, out: []u8, out_s: []u8) void {
        _ = out;
        _ = out_s;
        quantize_row_mxfp4_ref(kernel.in.ptr, kernel.blocks.ptr, @intCast(kernel.in.len));
    }
};

// quantize -> dequantize roundtrip on moderate values in [-1, 1]: validates the
// block struct layout and extern fn signatures, not the harness's random f32
// (which saturates the 4-bit scale and makes a roundtrip check vacuous).
fn verifyNvfp4(allocator: std.mem.Allocator, blocks: []BlockNvfp4) !void {
    var prng: std.Random.DefaultPrng = .init(generic.SEED);
    const random = prng.random();
    const in = try allocator.alloc(f32, blocks.len * 64);
    defer allocator.free(in);
    const out = try allocator.alloc(f32, blocks.len * 64);
    defer allocator.free(out);
    for (in) |*v| v.* = random.float(f32) * 2.0 - 1.0;
    for (blocks, 0..) |_, block_idx| in[block_idx * 64] = 1.0; // anchor amax >= 1
    quantize_row_nvfp4_ref(in.ptr, blocks.ptr, @intCast(in.len));
    dequantize_row_nvfp4(blocks.ptr, out.ptr, @intCast(in.len));
    for (blocks, 0..) |_, block_idx| {
        var amax: f32 = 0;
        for (0..64) |j| amax = @max(amax, @abs(in[block_idx * 64 + j]));
        const tol: f32 = 0.5 * amax + 1e-6;
        for (0..64) |j| {
            const weight_idx = block_idx * 64 + j;
            const err = @abs(out[weight_idx] - in[weight_idx]);
            if (err > tol) std.debug.panic(
                "llama.cpp nvfp4 quant roundtrip mismatch @{d}: err {d} > tol {d}",
                .{ weight_idx, err, tol },
            );
        }
    }
}

fn verifyMxfp4(allocator: std.mem.Allocator, blocks: []BlockMxfp4) !void {
    var prng: std.Random.DefaultPrng = .init(generic.SEED);
    const random = prng.random();
    const in = try allocator.alloc(f32, blocks.len * 32);
    defer allocator.free(in);
    const out = try allocator.alloc(f32, blocks.len * 32);
    defer allocator.free(out);
    for (in) |*v| v.* = random.float(f32) * 2.0 - 1.0;
    for (blocks, 0..) |_, block_idx| in[block_idx * 32] = 1.0; // anchor amax >= 1
    quantize_row_mxfp4_ref(in.ptr, blocks.ptr, @intCast(in.len));
    dequantize_row_mxfp4(blocks.ptr, out.ptr, @intCast(in.len));
    for (blocks, 0..) |_, block_idx| {
        var amax: f32 = 0;
        for (0..32) |j| amax = @max(amax, @abs(in[block_idx * 32 + j]));
        const tol: f32 = 0.5 * amax + 1e-6;
        for (0..32) |j| {
            const weight_idx = block_idx * 32 + j;
            const err = @abs(out[weight_idx] - in[weight_idx]);
            if (err > tol) std.debug.panic(
                "llama.cpp mxfp4 quant roundtrip mismatch @{d}: err {d} > tol {d}",
                .{ weight_idx, err, tol },
            );
        }
    }
}

pub fn main(init: std.process.Init) !void {
    const args = try harness.parseArgs(init.minimal.args.iterate());
    switch (args.scheme) {
        .nvfp4 => try harness.run(LlamaNvfp4QuantKernel, "llama.cpp", args.size_filter, args.timing, .none),
        .mxfp4 => try harness.run(LlamaMxfp4QuantKernel, "llama.cpp", args.size_filter, args.timing, .none),
        else => @panic("Args: llama.cpp quant scheme is nvfp4|mxfp4 only"),
    }
}
