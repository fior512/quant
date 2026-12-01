const std = @import("std");
const types = @import("types.zig");
const safetensors = @import("safetensors.zig");
const quant = @import("quant.zig");
const source = @import("source.zig");

const CACHE_LINE = std.atomic.cache_line;
comptime { std.debug.assert(source.UNIT_WEIGHT_SIZE % quant.CHUNK_SIZE == 0); } // unit = whole chunks

fn worker(shared: *Shared, buffers: source.Buffers) !void {
    var out_w_buf: [quant.OUT_WEIGHTS_SIZE]u8 align(CACHE_LINE) = undefined;
    var out_s_buf: [quant.OUT_SCALES_SIZE]u8 align(CACHE_LINE) = undefined;

    while (true) {
        // CLAIM WORKLOAD
        const unit_idx = shared.next.fetchAdd(1, .monotonic);
        if (unit_idx >= shared.units.len) return;
        const unit = shared.units[unit_idx];

        // IO FETCH
        const bytes = try source.fetch(shared.pool, unit, buffers);

        var chunks: quant.Chunks = .{
            .weights = bytes.weights,
            .scales = bytes.scales,
            .global_scale = unit.global_scale,
            .in_scheme = unit.scheme,
        };
        while (chunks.Next()) |in| {
            var out_it = shared.out_schemes.iterator();
            while (out_it.next()) |out_scheme| {
                const out = quant.Quantization(unit.scheme, out_scheme, in, &out_w_buf, &out_s_buf);
                std.mem.doNotOptimizeAway(out); //endpoint
            }
        }

        try source.release(shared.pool, unit);
    }
}

const Args = struct {
    path: []const []const u8,
    out_schemes: std.EnumSet(types.Scheme),
    threads: usize,
};

inline fn flags(gpa: std.mem.Allocator, args: std.process.Args.Iterator) !Args {
    var it = args;
    _ = it.skip();

    var rest: std.ArrayList([]const u8) = .empty;
    defer rest.deinit(gpa);

    while (it.next()) |arg| try rest.append(gpa, arg);
    if (rest.items.len < 3) return error.MissingArguments;

    // SCHEMES, comma list
    var out_schemes: std.EnumSet(types.Scheme) = .empty;
    var name_it = std.mem.splitScalar(u8, rest.items[rest.items.len - 2], ',');
    while (name_it.next()) |name| out_schemes.insert(
        std.meta.stringToEnum(types.Scheme, name) orelse return error.UnknownOutputScheme,
    );

    // THREADS
    const threads =
        std.fmt.parseInt(usize, rest.items[rest.items.len - 1], 10) catch
            return error.InvalidThreadCount;

    const cpu_count = try std.Thread.getCpuCount();
    if (threads == 0 or threads > cpu_count) return error.InvalidThreadCount;

    return Args{
        .path = try gpa.dupe([]const u8, rest.items[0 .. rest.items.len - 2]),
        .out_schemes = out_schemes,
        .threads = threads,
    };
}

const Shared = struct {
    next: std.atomic.Value(usize) align(CACHE_LINE) = .init(0), // done/in-progress
    pool: *const source.Pool,
    units: []const source.Unit, // work items, `Model.order` split
    out_schemes: std.EnumSet(types.Scheme),
};

pub fn main(init: std.process.Init) !void {
    const smp = std.heap.smp_allocator;
    var arena = std.heap.ArenaAllocator.init(smp);
    defer arena.deinit();

    // ARGS
    const args = try flags(init.gpa, init.minimal.args.iterate());
    defer init.gpa.free(args.path);
    const threads: []std.Thread = try init.gpa.alloc(std.Thread, args.threads);
    defer init.gpa.free(threads);

    // SOURCES
    const pool = try source.OpenPool(smp, init.io, args.path, threads.len);
    defer source.ClosePool(smp, pool);

    // MODEL parsing
    const model = try safetensors.Parser(pool.maps, arena.allocator());
    const units = try source.plan(arena.allocator(), model);

    // THREADPOOL
    var shared: Shared = .{
        .pool = &pool,
        .units = units,
        .out_schemes = args.out_schemes,
    };
    for (threads, 0..) |*thread, thread_idx| {
        const buffers = source.PoolBuffers(pool, thread_idx);
        thread.* = try std.Thread.spawn(.{}, worker, .{ &shared, buffers });
    }
    for (threads) |thread| thread.join();
}
