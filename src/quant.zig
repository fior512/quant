const std = @import("std");
pub const types = @import("types.zig");
const kernels = @import("kernels.zig");

pub const Input = struct {
    weights: []const u8,
    scales: []const u8,
    midpoint: []const u8, // .affine only
    global_scale: f32,
};

pub const CHUNK_SIZE = 0x40000; // 256KiB, max `Input.weights` size

const MAX_IN_WEIGHT_COUNT = blk: { // smallest in_t bits -> most weights per `Input`
    var min_bits: usize = std.math.maxInt(usize);
    for (std.enums.values(types.Scheme)) |in_scheme| {
        min_bits = @min(
            min_bits,
            types.Dtype.RECIPE.get(types.Scheme.RECIPE.get(in_scheme).weight).bits,
        );
    }
    break :blk CHUNK_SIZE * 8 / min_bits;
};

pub const OUT_WEIGHTS_SIZE = blk: { // max `Output.weights` size per `Input`
    var size: usize = 0;
    for (std.enums.values(
        types.Scheme,
    )) |out_scheme| size = @max(size, out_scheme.WeightsSize(MAX_IN_WEIGHT_COUNT));
    break :blk size;
};

pub const OUT_SCALES_SIZE = blk: { // max `Output.scales` size per `Input`
    var size: usize = 0;
    for (std.enums.values(
        types.Scheme,
    )) |out_scheme| size = @max(size, out_scheme.ScalesBytes(MAX_IN_WEIGHT_COUNT));
    break :blk size;
};

pub const Chunks = struct {
    weights: []const u8,
    scales: []const u8,
    global_scale: f32,
    in_scheme: types.Scheme,

    pub fn Next(chunks: *Chunks) ?Input {
        if (chunks.weights.len == 0) return null;

        // slice chunk
        const in_bits: usize = types.Dtype.RECIPE.get(
            types.Scheme.RECIPE.get(chunks.in_scheme).weight,
        ).bits;
        const weights_size = @min(CHUNK_SIZE, chunks.weights.len);
        const scales_size = chunks.in_scheme.ScalesBytes(weights_size * 8 / in_bits);
        const in: Input = .{
            .weights = chunks.weights[0..weights_size],
            .scales = chunks.scales[0..scales_size],
            .midpoint = &.{},
            .global_scale = chunks.global_scale,
        };
        chunks.weights = chunks.weights[weights_size..];
        chunks.scales = chunks.scales[scales_size..];
        return in;
    }
};

pub const Output = struct {
    weights: []const u8,
    scales: []const u8,
};

pub fn Quantization(
    in_scheme: types.Scheme,
    out_scheme: types.Scheme,
    in: Input,
    out_w_buf: []u8,
    out_s_buf: []u8,
) Output {
    // OUT LAYOUT
    const in_bits: usize = types.Dtype.RECIPE.get(types.Scheme.RECIPE.get(in_scheme).weight).bits;
    const weight_count = in.weights.len * 8 / in_bits;
    const out_bits: usize = types.Dtype.RECIPE.get(types.Scheme.RECIPE.get(out_scheme).weight).bits;
    const out_w = out_w_buf[0 .. weight_count * out_bits / 8]; // floor: partial out byte dropped
    const out_s = out_s_buf[0..out_scheme.ScalesBytes(weight_count)];

    switch (in_scheme.Plan(out_scheme)) {
        .skip => {
            @memcpy(out_w, in.weights);
            @memcpy(out_s, in.scales);
            return .{ .weights = out_w, .scales = out_s };
        },
        .quant => {},
    }

    const translation: types.Scheme.Translation = switch (in.midpoint.len) {
        0 => .RTN,
        else => .affine,
    };

    switch (in_scheme) {
        inline else => |c_in_scheme| switch (out_scheme) {
            inline else => |c_out_scheme| switch (translation) {
                inline else => |c_translation| chunk(
                    c_in_scheme,
                    c_out_scheme,
                    c_translation,
                    in,
                    out_w,
                    out_s,
                ),
            },
        },
    }
    return .{ .weights = out_w, .scales = out_s };
}

fn chunk(
    comptime in_scheme: types.Scheme,
    comptime out_scheme: types.Scheme,
    comptime translation: types.Scheme.Translation,
    in: Input,
    out_w: []u8,
    out_s: []u8,
) void {
    const out_recipe = comptime types.Scheme.RECIPE.get(out_scheme);
    const WEIGHTS_PER_BLOCK = comptime if (out_recipe.scale == null) in_scheme.Block() else @max(
        in_scheme.Block(),
        out_scheme.Block(),
    );
    const BLOCK_SIZE = comptime in_scheme.WeightsSize(WEIGHTS_PER_BLOCK);
    const SCALES_PER_BLOCK = comptime if (out_recipe.scale == null) 1 else out_scheme.ScalesPerBlock(
        WEIGHTS_PER_BLOCK,
    );
    const BLOCKS_PER_BATCH = if (out_recipe.scale != null)
        @min(8, @max(1, 16 / SCALES_PER_BLOCK))
    else
        1;

    std.debug.assert(WEIGHTS_PER_BLOCK % in_scheme.Block() == 0);
    if (out_recipe.scale != null) std.debug.assert(WEIGHTS_PER_BLOCK % out_scheme.Block() == 0);
    const block_count = in.weights.len / BLOCK_SIZE;

    // QUANT: SIMD over out_t scale per block
    var block_idx: usize = 0;
    while (block_idx + BLOCKS_PER_BATCH <= block_count) : (block_idx += BLOCKS_PER_BATCH) {
        batch(
            in_scheme,
            out_scheme,
            translation,
            BLOCKS_PER_BATCH,
            in,
            out_w,
            out_s,
            block_idx,
        );
    }

    // QUANT: tail
    while (block_idx < block_count) : (block_idx += 1) {
        batch(in_scheme, out_scheme, translation, 1, in, out_w, out_s, block_idx);
    }
}

fn batch(
    comptime in_scheme: types.Scheme,
    comptime out_scheme: types.Scheme,
    comptime translation: types.Scheme.Translation,
    comptime BLOCKS_PER_BATCH: usize,
    in: Input,
    out_w: []u8,
    out_s: []u8,
    first_block_idx: usize,
) void {
    //pipeline: unpack() -> decode() -> translate -> encode() -> pack()

    // LAYOUT
    const in_recipe = comptime types.Scheme.RECIPE.get(in_scheme);
    const out_recipe = comptime types.Scheme.RECIPE.get(out_scheme);
    const weight_t = comptime types.Dtype.RECIPE.get(in_recipe.weight);
    const out_t = comptime types.Dtype.RECIPE.get(out_recipe.weight);
    const WEIGHTS_PER_BLOCK = comptime if (out_recipe.scale == null) in_scheme.Block() else @max(
        in_scheme.Block(),
        out_scheme.Block(),
    );
    const Lanes = @Vector(WEIGHTS_PER_BLOCK, f32);
    const block_size = comptime in_scheme.WeightsSize(WEIGHTS_PER_BLOCK);
    const out_block_size = comptime out_scheme.WeightsSize(WEIGHTS_PER_BLOCK);

    // DECODE & ENCODE
    var weights: [BLOCKS_PER_BATCH]Lanes = undefined;
    for (&weights, 0..) |*weight, batch_block_idx| {
        const block_idx = first_block_idx + batch_block_idx;

        // DECODE (int_t -> f32)
        const unpacked = kernels.unpack(
            weight_t,
            WEIGHTS_PER_BLOCK,
            in.weights[block_idx * block_size ..][0..block_size],
        );
        const values = kernels.decode(weight_t, WEIGHTS_PER_BLOCK, unpacked);

        // TRANSLATE (f32)
        const scales = scaleIn(in_scheme, WEIGHTS_PER_BLOCK, in, block_idx);
        weight.* = switch (translation) {
            .affine => blk: { // s(q-z) -> sq + -zs; FMA rewrite
                const midpoint: Lanes = midpointIn(in_scheme, WEIGHTS_PER_BLOCK, in, block_idx);
                break :blk @mulAdd(Lanes, values, scales, -midpoint * scales);
            },
            .RTN => values * @as(Lanes, scales),
        };
    }

    // SCALE (f32 -> out scales)
    const SCALES_PER_BLOCK = comptime if (out_recipe.scale == null) 1 else out_scheme.ScalesPerBlock(
        WEIGHTS_PER_BLOCK,
    );
    const OUT_BLOCK = comptime if (out_recipe.scale == null) WEIGHTS_PER_BLOCK else out_scheme.Block();
    const inv_scales: [BLOCKS_PER_BATCH][SCALES_PER_BLOCK]f32 = if (out_recipe.scale == null)
        @splat(@splat(1.0))
    else
        @bitCast(
            scaleOut(
                out_scheme,
                WEIGHTS_PER_BLOCK,
                BLOCKS_PER_BATCH,
                &weights,
                out_s,
                first_block_idx,
            ),
        );

    // ENCODE (f32 -> out_scheme)
    for (weights, inv_scales, 0..) |weight, block_scales, batch_block_idx| {
        var inv_scale: [SCALES_PER_BLOCK]@Vector(OUT_BLOCK, f32) = undefined;
        inline for (&inv_scale, block_scales) |*lanes, scale| lanes.* = @splat(scale);
        const encoded = kernels.encode(
            out_t,
            WEIGHTS_PER_BLOCK,
            weight * @as(Lanes, @bitCast(inv_scale)),
        );
        out_w[(first_block_idx + batch_block_idx) * out_block_size ..][0..out_block_size].* = kernels.pack(
            out_t,
            WEIGHTS_PER_BLOCK,
            encoded,
        );
    }
}

fn scaleIn(
    comptime in_scheme: types.Scheme,
    comptime WEIGHTS_PER_BLOCK: usize,
    in: Input,
    block_idx: usize,
) @Vector(WEIGHTS_PER_BLOCK, f32) {
    // resolve scale layout
    const in_recipe = comptime types.Scheme.RECIPE.get(in_scheme);
    const scale_t = in_recipe.scale orelse return @splat(in.global_scale);
    const scale_recipe = comptime types.Dtype.RECIPE.get(scale_t);
    const SCALE_SIZE = comptime in_scheme.ScaleSize();
    const SCALES_PER_BLOCK = comptime in_scheme.ScalesPerBlock(WEIGHTS_PER_BLOCK);

    var scales: [SCALES_PER_BLOCK]@Vector(in_scheme.Block(), f32) = undefined;
    inline for (&scales, 0..) |*scale, block_scale_idx| { // DECODE
        const scale_idx = block_idx * SCALES_PER_BLOCK + block_scale_idx;
        const unpacked = kernels.unpack(
            scale_recipe,
            1,
            in.scales[scale_idx * SCALE_SIZE ..][0..SCALE_SIZE],
        );
        const decoded = kernels.decode(scale_recipe, 1, unpacked)[0];

        scale.* = @splat(decoded * in.global_scale);
    }
    return @bitCast(scales);
}

fn midpointIn(
    comptime in_scheme: types.Scheme,
    comptime WEIGHTS_PER_BLOCK: usize,
    in: Input,
    block_idx: usize,
) @Vector(WEIGHTS_PER_BLOCK, f32) {
    const MIDPOINTS_PER_BLOCK = comptime in_scheme.ScalesPerBlock(WEIGHTS_PER_BLOCK);
    var midpoints: [MIDPOINTS_PER_BLOCK]@Vector(in_scheme.Block(), f32) = undefined;
    inline for (&midpoints, 0..) |*midpoint, block_midpoint_idx| {
        midpoint.* = @splat(
            @floatFromInt(in.midpoint[block_idx * MIDPOINTS_PER_BLOCK + block_midpoint_idx]),
        );
    }
    return @bitCast(midpoints);
}

fn scaleOut(
    comptime out_scheme: types.Scheme,
    comptime WEIGHTS_PER_BLOCK: usize,
    comptime BLOCKS_PER_BATCH: usize,
    weights: *const [BLOCKS_PER_BATCH]@Vector(WEIGHTS_PER_BLOCK, f32),
    scales: []u8,
    first_block_idx: usize,
) @Vector(BLOCKS_PER_BATCH * out_scheme.ScalesPerBlock(WEIGHTS_PER_BLOCK), f32) {
    // SCALE LAYOUT
    const out_recipe = comptime types.Scheme.RECIPE.get(out_scheme);
    const scale_t = out_recipe.scale orelse return @splat(1.0);
    const scale_recipe = comptime types.Dtype.RECIPE.get(scale_t);
    const SCALE_SIZE = comptime out_scheme.ScaleSize();
    const SCALES_PER_BLOCK = comptime out_scheme.ScalesPerBlock(WEIGHTS_PER_BLOCK);
    const SCALE_COUNT = BLOCKS_PER_BATCH * SCALES_PER_BLOCK;
    const ScaleBlock = @Vector(out_scheme.Block(), f32);
    const Scales = @Vector(SCALE_COUNT, f32);

    // REDUCE BLOCK MAGNITUDE
    const scale_blocks: [SCALE_COUNT]ScaleBlock = @bitCast(weights.*);
    var absmax: Scales = undefined;
    inline for (scale_blocks, 0..) |scale_block, scale_idx| absmax[scale_idx] = kernels.absMax(
        out_scheme.Block(),
        scale_block,
    );

    // ENCODE
    const encoded = kernels.encode(
        scale_recipe,
        SCALE_COUNT,
        absmax / @as(Scales, @splat(out_recipe.absmax)),
    );
    const scale_offset = first_block_idx * SCALES_PER_BLOCK * SCALE_SIZE;
    scales[scale_offset..][0 .. SCALE_COUNT * SCALE_SIZE].* = kernels.pack(
        scale_recipe,
        SCALE_COUNT,
        encoded,
    );

    // INVERT
    const decoded = kernels.decode(scale_recipe, SCALE_COUNT, encoded);
    const zero: Scales = @splat(0);
    return @select(f32, decoded == zero, zero, @as(Scales, @splat(1.0)) / decoded);
}

// -------------------------------------------------------------------------------------
// TESTS

test "quant: nvfp4" {
    const weights: [16]u8 = @bitCast(
        @as([2][8]u8, @splat(.{ 0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE })),
    );
    const scales = [_]u8{ 0x38, 0x30 }; // e4m3: 1.0, 0.5
    const in: Input = .{
        .weights = &weights,
        .scales = &scales,
        .midpoint = &.{},
        .global_scale = 2.0,
    };

    const want = [32]f32{
        0, 1, 2, 3, 4, 6, 8, 12, -0.0, -1, -2, -3, -4, -6, -8, -12, // e2m1 * 1.0 * 2.0
        0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6, // e2m1 * 0.5 * 2.0
    };

    var out_f32: [32]f32 = undefined;
    _ = Quantization(.nvfp4, .f32, in, @ptrCast(&out_f32), &.{});
    for (want, out_f32) |w, got| try std.testing.expectEqual(
        @as(u32, @bitCast(w)),
        @as(u32, @bitCast(got)),
    ); // bits: -0.0 != 0.0

    var out_f16: [32]f16 = undefined;
    _ = Quantization(.nvfp4, .f16, in, @ptrCast(&out_f16), &.{});
    for (want, out_f16) |w, got| try std.testing.expectEqual(
        @as(u16, @bitCast(@as(f16, @floatCast(w)))),
        @as(u16, @bitCast(got)),
    );

    var out_bf16: [32]u16 = undefined;
    _ = Quantization(.nvfp4, .bf16, in, @ptrCast(&out_bf16), &.{});
    for (want, out_bf16) |w, got| try std.testing.expectEqual(
        @as(u16, @truncate(@as(u32, @bitCast(w)) >> 16)),
        got,
    ); // exact values: bf16 == high u16
}

test "quant: mxfp4" {
    const weights: [32]u8 = @bitCast(
        @as([4][8]u8, @splat(.{ 0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE })),
    );
    const scales = [_]u8{ 0x80, 0x7F }; // e8m0: 2^1, 2^0
    const in: Input = .{
        .weights = &weights,
        .scales = &scales,
        .midpoint = &.{},
        .global_scale = 1.0,
    };

    const x2 = [16]f32{ 0, 1, 2, 3, 4, 6, 8, 12, -0.0, -1, -2, -3, -4, -6, -8, -12 };
    const x1 = [16]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6 };
    const want = x2 ++ x2 ++ x1 ++ x1;

    var out_f32: [64]f32 = undefined;
    _ = Quantization(.mxfp4, .f32, in, @ptrCast(&out_f32), &.{});
    for (want, out_f32) |w, got| try std.testing.expectEqual(
        @as(u32, @bitCast(w)),
        @as(u32, @bitCast(got)),
    );

    var out_f16: [64]f16 = undefined;
    _ = Quantization(.mxfp4, .f16, in, @ptrCast(&out_f16), &.{});
    for (want, out_f16) |w, got| try std.testing.expectEqual(
        @as(u16, @bitCast(@as(f16, @floatCast(w)))),
        @as(u16, @bitCast(got)),
    );

    var out_bf16: [64]u16 = undefined;
    _ = Quantization(.mxfp4, .bf16, in, @ptrCast(&out_bf16), &.{});
    for (want, out_bf16) |w, got| try std.testing.expectEqual(
        @as(u16, @truncate(@as(u32, @bitCast(w)) >> 16)),
        got,
    );
}
