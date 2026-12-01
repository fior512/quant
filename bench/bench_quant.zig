const std = @import("std");
const quant = @import("quant");
const harness = @import("harness.zig");
const generic = @import("generic.zig");

const ALIGN: std.mem.Alignment = .fromByteUnits(generic.CACHE_LINE_SIZE);

fn QuantKernel(comptime scheme: generic.Scheme, comptime out_scheme: generic.Scheme) type {
    return struct {
        pub const SCHEME: generic.Scheme = scheme;
        pub const OUTPUT: generic.Scheme = out_scheme;

        input: quant.Input,

        pub fn Prepare(allocator: std.mem.Allocator, logical: *const harness.Logical) !@This() {
            const weights = try allocator.alignedAlloc(u8, ALIGN, logical.weights.len);
            @memcpy(weights, logical.weights);
            const scales = try allocator.alignedAlloc(u8, ALIGN, logical.scales.len);
            @memcpy(scales, logical.scales);
            return .{
                .input = .{
                    .weights = weights,
                    .scales = scales,
                    .midpoint = &.{},
                    .global_scale = 1.0,
                },
            };
        }

        pub noinline fn Run(kernel: *const @This(), out: []u8, out_s: []u8) void {
            _ = quant.Quantization(scheme, out_scheme, kernel.input, out, out_s);
        }
    };
}

// in == out: weights and scales copied as is
fn CopyKernel(comptime scheme: generic.Scheme) type {
    return struct {
        pub const SCHEME: generic.Scheme = scheme;
        pub const OUTPUT: generic.Scheme = scheme;

        weights: []const u8,
        scales: []const u8,

        pub fn Prepare(allocator: std.mem.Allocator, logical: *const harness.Logical) !@This() {
            const weights = try allocator.alignedAlloc(u8, ALIGN, logical.weights.len);
            @memcpy(weights, logical.weights);
            const scales = try allocator.alignedAlloc(u8, ALIGN, logical.scales.len);
            @memcpy(scales, logical.scales);
            return .{ .weights = weights, .scales = scales };
        }

        pub noinline fn Run(kernel: *const @This(), out: []u8, out_s: []u8) void {
            @memcpy(out, kernel.weights);
            @memcpy(out_s, kernel.scales);
        }
    };
}

pub fn main(init: std.process.Init) !void {
    const args = try harness.parseArgs(init.minimal.args.iterate());
    switch (args.scheme) {
        inline else => |c_scheme| switch (args.out_scheme) {
            inline else => |c_out_scheme| if (comptime c_scheme == c_out_scheme)
                try harness.run(CopyKernel(c_scheme), "copy     ", args.size_filter, args.timing, .none)
            else
                try harness.run(QuantKernel(c_scheme, c_out_scheme), "quant    ", args.size_filter, args.timing, .exact),
        },
    }
}
