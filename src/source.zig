const std = @import("std");
const linux = std.os.linux;
const types = @import("types.zig");
const safetensors = @import("safetensors.zig");

pub const UNIT_WEIGHT_SIZE = 0x800000; // 8MiB, one O_DIRECT read -> 64 x 128KiB nvme requests
pub const UNIT_SCALES_SIZE = UNIT_WEIGHT_SIZE / 8; // smallest scale block: nvfp4 16 elements -> 8 B -> 1 scale
const DIRECT_ALIGN = 4096; // O_DIRECT offset/len/buffer
const RESIDENT_MIN_PERCENT = 90; // page cache hit rate to keep `mapped`
const RESIDENT_SAMPLE_COUNT = 256; // pages probed per file

pub const IoMode = enum {
    mapped, // page cache hot: mmap slices
    streamed, // page cache cold: O_DIRECT pread
};

pub const Source = struct {
    map: []align(std.heap.page_size_min) const u8, // whole file, read-only
    direct_fd: std.posix.fd_t, // O_DIRECT, -1 when `mapped`
    mode: IoMode,
};

pub const Unit = struct { // file-absolute offsets
    weight_offset: u64,
    scale_offset: u64,
    weight_size: u32,
    scale_size: u32,
    layer_idx: u32,
    file_idx: u32,
    global_scale: f32,
    scheme: types.Scheme, // in_t
};

pub const Buffers = struct { // one per worker, IoMode.streamed only
    weights: []align(DIRECT_ALIGN) u8,
    scales: []align(DIRECT_ALIGN) u8,

    pub const WEIGHTS_SIZE = UNIT_WEIGHT_SIZE + 2 * DIRECT_ALIGN;
    pub const SCALES_SIZE = UNIT_SCALES_SIZE + 2 * DIRECT_ALIGN;
};

pub const Bytes = struct {
    weights: []const u8,
    scales: []const u8,
};

pub const Pool = struct {
    sources: []Source, // `files` idx -> source
    maps: [][]const u8, // `files` idx -> `Source.map`
    weight_bufs: []align(DIRECT_ALIGN) u8, // `Buffers.WEIGHTS_SIZE` per worker, empty when all `mapped`
    scale_bufs: []align(DIRECT_ALIGN) u8, // `Buffers.SCALES_SIZE` per worker, empty when all `mapped`
};

pub fn OpenPool(
    gpa: std.mem.Allocator,
    io: std.Io,
    paths: []const []const u8,
    worker_count: usize,
) !Pool {
    // SOURCES
    const sources = try gpa.alloc(Source, paths.len);
    errdefer gpa.free(sources);
    var source_count: usize = 0;
    errdefer for (sources[0..source_count]) |file_source| close(file_source);
    for (paths, sources) |path, *file_source| {
        file_source.* = try open(io, path);
        source_count += 1;
    }

    // MAPS
    const maps = try gpa.alloc([]const u8, sources.len);
    errdefer gpa.free(maps);
    for (sources, maps) |file_source, *map| map.* = file_source.map;

    // STREAM BUFFERS
    var is_streamed = false;
    for (sources) |file_source| switch (file_source.mode) {
        .mapped => {},
        .streamed => is_streamed = true,
    };
    const buffer_count: usize = if (is_streamed) worker_count else 0;
    const weight_bufs = try gpa.alignedAlloc(
        u8,
        .fromByteUnits(DIRECT_ALIGN),
        buffer_count * Buffers.WEIGHTS_SIZE,
    );
    errdefer gpa.free(weight_bufs);
    const scale_bufs = try gpa.alignedAlloc(
        u8,
        .fromByteUnits(DIRECT_ALIGN),
        buffer_count * Buffers.SCALES_SIZE,
    );

    return .{
        .sources = sources,
        .maps = maps,
        .weight_bufs = weight_bufs,
        .scale_bufs = scale_bufs,
    };
}

pub fn ClosePool(gpa: std.mem.Allocator, pool: Pool) void {
    gpa.free(pool.scale_bufs);
    gpa.free(pool.weight_bufs);
    gpa.free(pool.maps);
    for (pool.sources) |file_source| close(file_source);
    gpa.free(pool.sources);
}

pub fn PoolBuffers(pool: Pool, worker_idx: usize) Buffers {
    if (pool.weight_bufs.len == 0) return .{ .weights = &.{}, .scales = &.{} }; // all `mapped`
    return .{
        .weights = @alignCast(
            pool.weight_bufs[worker_idx * Buffers.WEIGHTS_SIZE ..][0..Buffers.WEIGHTS_SIZE],
        ),
        .scales = @alignCast(
            pool.scale_bufs[worker_idx * Buffers.SCALES_SIZE ..][0..Buffers.SCALES_SIZE],
        ),
    };
}

fn open(io: std.Io, path: []const u8) !Source {
    // MMAP
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io); // mapping outlives fd
    const file_size: usize = @intCast(try file.length(io));
    const map = try std.posix.mmap(
        null,
        file_size,
        .{ .READ = true },
        .{ .TYPE = .SHARED },
        file.handle,
        0,
    );
    errdefer std.posix.munmap(map);

    // RESIDENCY
    const page_count = (map.len + std.heap.pageSize() - 1) / std.heap.pageSize();
    const sample_count: usize = @min(
        RESIDENT_SAMPLE_COUNT,
        page_count,
    );
    var resident_count: usize = 0;
    for (0..sample_count) |sample_idx| {
        const page_idx = sample_idx * page_count / sample_count;
        var page: [1]u8 = undefined;
        try std.posix.mincore(
            @alignCast(@constCast(map[page_idx * std.heap.pageSize() ..].ptr)),
            std.heap.pageSize(),
            &page,
        );
        resident_count += page[0] & 1;
    }
    const mode: IoMode = if (resident_count * 100 >= sample_count * RESIDENT_MIN_PERCENT) .mapped else .streamed; //auto select

    // DIRECT FD
    const direct_fd: std.posix.fd_t = switch (mode) {
        .mapped => -1,
        .streamed => try std.posix.openat(
            std.posix.AT.FDCWD,
            path,
            .{ .ACCMODE = .RDONLY, .DIRECT = true, .CLOEXEC = true },
            0,
        ),
    };
    return .{ .map = map, .direct_fd = direct_fd, .mode = mode };
}

fn close(source: Source) void {
    std.posix.munmap(source.map);
    switch (source.mode) {
        .mapped => {},
        .streamed => _ = linux.close(source.direct_fd),
    }
}

pub fn plan(arena: std.mem.Allocator, model: safetensors.Model) ![]Unit {
    var units: std.ArrayList(Unit) = .empty;
    for (model.order) |layer_idx| {
        const layer = model.layers[layer_idx];
        const in_scheme = layer.scheme orelse continue;

        // SPLIT
        const weight_bits: u64 = types.Dtype.RECIPE.get(
            types.Scheme.RECIPE.get(in_scheme).weight,
        ).bits;
        var weight_done: u64 = 0;
        var scale_done: u64 = 0;
        while (weight_done < layer.weight_size) {
            const weight_size: u64 = @min(UNIT_WEIGHT_SIZE, layer.weight_size - weight_done);
            const scale_size = types.Scheme.ScalesBytes(
                in_scheme,
                @intCast(weight_size * 8 / weight_bits),
            );
            try units.append(arena, .{
                .weight_offset = layer.weight_offset + weight_done,
                .scale_offset = layer.scale_offset + scale_done,
                .weight_size = @intCast(weight_size),
                .scale_size = @intCast(scale_size),
                .layer_idx = layer_idx,
                .file_idx = model.layer_file_idxs[layer_idx],
                .global_scale = layer.global_scale,
                .scheme = in_scheme,
            });
            weight_done += weight_size;
            scale_done += scale_size;
        }
    }
    return units.items;
}

pub fn fetch(pool: *const Pool, unit: Unit, buffers: Buffers) !Bytes {
    const source = pool.sources[unit.file_idx];
    switch (source.mode) {
        .mapped => return .{
            .weights = source.map[@intCast(unit.weight_offset)..][0..unit.weight_size],
            .scales = source.map[@intCast(unit.scale_offset)..][0..unit.scale_size],
        },
        .streamed => return .{
            .weights = try readDirect(
                source.direct_fd,
                unit.weight_offset,
                unit.weight_size,
                buffers.weights,
            ),
            .scales = try readDirect(
                source.direct_fd,
                unit.scale_offset,
                unit.scale_size,
                buffers.scales,
            ),
        },
    }
}

pub fn release(pool: *const Pool, unit: Unit) !void {
    const source = pool.sources[unit.file_idx];
    switch (source.mode) {
        .mapped => {
            try dropPages(source.map, unit.weight_offset, unit.weight_size);
            try dropPages(source.map, unit.scale_offset, unit.scale_size);
        },
        .streamed => {},
    }
}

fn readDirect(
    fd: std.posix.fd_t,
    offset: u64,
    size: u32,
    buf: []align(DIRECT_ALIGN) u8,
) ![]const u8 {
    // ALIGN
    if (size == 0) return buf[0..0];
    const begin = std.mem.alignBackward(u64, offset, DIRECT_ALIGN);
    const end = std.mem.alignForward(u64, offset + size, DIRECT_ALIGN);
    std.debug.assert(end - begin <= buf.len);

    // PREAD
    var done: u64 = 0;
    while (begin + done < offset + size) {
        const rc = linux.pread(
            fd,
            buf[@intCast(done)..].ptr,
            @intCast(end - begin - done),
            @intCast(begin + done),
        );
        switch (linux.errno(rc)) {
            .SUCCESS => {},
            .INTR => continue,
            else => |err| return std.posix.unexpectedErrno(err),
        }
        if (rc == 0) return error.UnexpectedEndOfFile;
        done += rc;
    }
    return buf[@intCast(offset - begin)..][0..size];
}

fn dropPages(map: []align(std.heap.page_size_min) const u8, offset: u64, size: u32) !void {
    const page_begin = std.mem.alignForward(
        usize,
        @intCast(offset),
        std.heap.pageSize(),
    ); // interior pages only
    const page_end = std.mem.alignBackward(usize, @intCast(offset + size), std.heap.pageSize());
    if (page_end <= page_begin) return;
    try std.posix.madvise(
        @alignCast(@constCast(map[page_begin..].ptr)),
        page_end - page_begin,
        std.posix.MADV.DONTNEED,
    );
}

// -------------------------------------------------------------------------------------
// TESTS

test "source: readDirect == mapped bytes, unaligned + eof" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    // file: 3 pages + 123 B, byte = idx * 7
    var data: [3 * DIRECT_ALIGN + 123]u8 = undefined;
    for (&data, 0..) |*byte, idx| byte.* = @truncate(idx *% 7);
    const file = try tmp.dir.createFile(io, "data.bin", .{ .read = true });
    defer file.close(io);
    try file.writePositionalAll(io, &data, 0);

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path_size = try tmp.dir.realPathFile(io, "data.bin", &path_buf);
    const direct_fd = try std.posix.openat(
        std.posix.AT.FDCWD,
        path_buf[0..path_size],
        .{ .ACCMODE = .RDONLY, .DIRECT = true, .CLOEXEC = true },
        0,
    );
    defer _ = linux.close(direct_fd);

    const buf = try std.testing.allocator.alignedAlloc(
        u8,
        .fromByteUnits(DIRECT_ALIGN),
        4 * DIRECT_ALIGN,
    );
    defer std.testing.allocator.free(buf);

    const CASES = [_]struct { offset: u64, size: u32 }{
        .{ .offset = 0, .size = DIRECT_ALIGN }, // aligned
        .{ .offset = 1, .size = 10 }, // inside one page
        .{ .offset = 4000, .size = 200 }, // crosses page
        .{ .offset = 2 * DIRECT_ALIGN + 5, .size = DIRECT_ALIGN + 118 }, // ends at eof
        .{ .offset = 17, .size = 0 }, // empty
    };
    for (CASES) |case| {
        const got = try readDirect(direct_fd, case.offset, case.size, @alignCast(buf));
        try std.testing.expectEqualSlices(u8, data[@intCast(case.offset)..][0..case.size], got);
    }
}
