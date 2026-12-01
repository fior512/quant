const std = @import("std");
const types = @import("types.zig");

// LAYOUT:
// [u64 .little header_size][json, header, header_size][binary data]
// "name": { "dtype": "U8", "shape": [..], "data_offsets": [begin, end) } // absolute = 8+header_size+data_offsets
// can contain "__metadata__" header apparently

pub const Layer = struct {
    // offsets are in file-absolut
    name: []const u8,
    dtype: []const u8,
    shape: []const u64,
    weight_offset: u64,
    weight_size: u64,
    scale_offset: u64,
    midpoint_offset: u64, // 0=RTN
    global_scale: f32,
    scheme: ?types.Scheme, // in_t
                           

    pub fn weightCount(layer: Layer) u64 {
        var count: u64 = 1;
        for (layer.shape) |dim| count *= dim;
        return count;
    }
};

const Header = struct { // json line
    layer: []const u8,
    weight: []const u8,
    scale: []const u8,
    global: ?[]const u8,
    midpoint: ?[]const u8, // RTN: null
    is_inverse: bool, // global scale may be 1/x
};

const HEADERS = [_]Header{ // format to parse
    .{
        .layer = ".weight",
        .weight = ".weight",
        .scale = ".weight_scale",
        .global = ".weight_scale_2",
        .midpoint = null,
        .is_inverse = false,
    },
    .{
        .layer = ".weight",
        .weight = ".weight_packed",
        .scale = ".weight_scale",
        .global = ".weight_global_scale",
        .midpoint = ".weight_zero_point",
        .is_inverse = true,
    },
    .{
        .layer = "",
        .weight = "_blocks",
        .scale = "_scales",
        .global = null,
        .midpoint = null,
        .is_inverse = false,
    },
};

pub const Model = struct { // all files fused
    layers: []const Layer,
    layer_file_idxs: []const u32, // layer idx -> file idx
    order: []const u32, // layer idxs, sort()
};

pub fn Parser(maps: []const []const u8, arena: std.mem.Allocator) !Model {
    var layers: std.ArrayList(Layer) = .empty;
    var layer_file_idxs: std.ArrayList(u32) = .empty;
    for (maps, 0..) |map, file_idx| {
        const file_layers = try parseJson(map, arena);
        try layers.appendSlice(arena, file_layers);
        try layer_file_idxs.appendNTimes(arena, @intCast(file_idx), file_layers.len);
    }
    return .{
        .layers = layers.items,
        .layer_file_idxs = layer_file_idxs.items,
        .order = try sort(arena, layers.items),
    };
}

const Tensor = struct {
    dtype: []const u8 = "",
    shape: []const u64 = &.{},
    data_offsets: [2]u64 = .{ 0, 0 },
};
const Tensors = std.StringArrayHashMapUnmanaged(Tensor);

pub inline fn parseJson(map: []const u8, arena: std.mem.Allocator) ![]Layer {
    //HEADER fetch
    if (map.len < 8) return error.InvalidHeader;
    const header_size = std.mem.readInt(u64, map[0..8], .little);
    if (header_size > map.len - 8) return error.InvalidHeader;
    const start = 8 + header_size; // u64 + header
    const bytes = map[8..][0..@intCast(header_size)]; // HEADER

    //JSON to name
    const tensors = &(try std.json.parseFromSliceLeaky(
        std.json.ArrayHashMap(Tensor),
        arena,
        bytes,
        .{ .ignore_unknown_fields = true, .allocate = .alloc_always }, // skip optional metadata; strings copied out of `map`
    )).map;

    // validate offsets
    for (tensors.values()) |tensor| {
        const offsets = tensor.data_offsets;
        if (offsets[1] < offsets[0] or offsets[1] > map.len - start) return error.InvalidHeader;
    }

    // PARSE
    var layers: std.ArrayList(Layer) = try .initCapacity(arena, tensors.count());
    const isParsed = try arena.alloc(bool, tensors.count());
    @memset(isParsed, false);

    // parse quantized
    for (tensors.keys(), tensors.values()) |name, weight| {
        const layer = try toLayer(
            arena,
            tensors,
            isParsed,
            map,
            start,
            name,
            weight,
        ) orelse continue;
        layers.appendAssumeCapacity(layer);
    }

    // parse unnamed
    for (tensors.keys(), tensors.values(), isParsed) |name, tensor, used| {
        if (used or std.mem.eql(u8, name, "__metadata__")) continue;
        layers.appendAssumeCapacity(.{
            .name = name,
            .dtype = tensor.dtype,
            .shape = tensor.shape,
            .weight_offset = start + tensor.data_offsets[0],
            .weight_size = tensor.data_offsets[1] - tensor.data_offsets[0],
            .scale_offset = 0,
            .midpoint_offset = 0,
            .global_scale = 1.0,
            .scheme = if (types.Dtype.NameToDtype(
                tensor.dtype,
            )) |plain_t| types.Scheme.DtypeToScheme(
                plain_t,
            ) else null, // "I64" | "BOOL" | "U8" -> null
        });
    }

    return layers.items;
}

pub fn sort(arena: std.mem.Allocator, layers: []const Layer) ![]u32 {
    // keeping large Layers first helps for tail latency
    // otherwise we get most workers ending with no additional work
    // and others with very long layers to proceed
    std.debug.assert(layers.len <= std.math.maxInt(u32));
    const order = try arena.alloc(u32, layers.len);
    for (order, 0..) |*o, idx| o.* = @intCast(idx);
    std.mem.sortUnstable(u32, order, layers, struct {
        fn f(layer: []const Layer, a: u32, b: u32) bool {
            return layer[a].weightCount() > layer[b].weightCount();
        }
    }.f);
    return order;
}

fn toLayer(
    arena: std.mem.Allocator,
    tensors: *const Tensors,
    isParsed: []bool,
    map: []const u8,
    start: u64,
    name: []const u8,
    weight: Tensor,
) !?Layer {
    const header: Header = blk: {
        for (HEADERS) |cand| { //shadow header
            if (std.mem.endsWith(u8, name, cand.weight)) break :blk cand;
        }
        return null;
    };
    const prefix = name[0 .. name.len - header.weight.len];
    var name_buf: [512]u8 = undefined;

    // SCALE to SCHEME
    const scale_name = try std.fmt.bufPrint(&name_buf, "{s}{s}", .{ prefix, header.scale });
    const scale_idx = tensors.getIndex(scale_name) orelse return null;
    const scale = tensors.values()[scale_idx];
    const scale_t = types.Dtype.NameToDtype(scale.dtype) orelse return error.UnknownScheme;
    const weight_size = weight.data_offsets[1] - weight.data_offsets[0];
    const scale_size = scale.data_offsets[1] - scale.data_offsets[0];
    const isScalar = scale_size == types.Dtype.RECIPE.get(scale_t).bits / 8;
    const scheme = if (isScalar) //TODO
        types.Scheme.DtypeToScheme(
            types.Dtype.NameToDtype(weight.dtype) orelse return error.UnknownScheme,
        ) orelse return error.UnknownScheme
    else
        types.Scheme.ScaleToScheme(scale_t) orelse return error.UnknownScheme;

    // SCALE LAYOUT
    if (!isScalar) {
        if (weight_size % scheme.BlockSize() != 0) return error.ScaleLayout;
        if (weight_size / scheme.BlockSize() * scheme.ScaleSize() != scale_size) return error.ScaleLayout;
    }

    // GLOBAL SCALE
    var global_idx: ?usize = if (isScalar) scale_idx else null;
    if (header.global) |global_suffix| if (types.Scheme.RECIPE.get(
        scheme,
    ).global_scale and !isScalar) {
        const global_name = try std.fmt.bufPrint(&name_buf, "{s}{s}", .{ prefix, global_suffix });
        global_idx = tensors.getIndex(global_name) orelse return error.MissingGLobalScale;
    };
    var global_scale: f32 = 1.0; // no scale
    if (global_idx) |idx| {
        const global_offset = start + tensors.values()[idx].data_offsets[0];
        if (global_offset > map.len - 4) return error.InvalidHeader;
        global_scale = @bitCast(std.mem.readInt(u32, map[@intCast(global_offset)..][0..4], .little));
        if (header.is_inverse and !isScalar) global_scale = 1.0 / global_scale; // turn back on
        isParsed[idx] = true;
    }

    // MIDPOINT
    if (header.midpoint) |midpoint_suffix| {
        const midpoint_name = try std.fmt.bufPrint(
            &name_buf,
            "{s}{s}",
            .{ prefix, midpoint_suffix },
        );
        if (tensors.getIndex(
            midpoint_name,
        ) != null) return error.MidpointLayout; // I32 packed along rows not handled
    }
    const midpoint_offset: u64 = 0; // 0=RTN

    // SHAPE
    if (weight.shape.len == 0) return error.ScaleLayout;
    const shape = try arena.dupe(u64, weight.shape);
    const weight_bits = types.Dtype.RECIPE.get(types.Scheme.RECIPE.get(scheme).weight).bits;
    var row_count: u64 = 1;
    for (shape[0 .. shape.len - 1]) |dim| row_count *= dim;
    shape[shape.len - 1] = weight_size * 8 / weight_bits / row_count; // agnostic storage : U8 | I32 | F8_E4M3

    isParsed[scale_idx] = true;
    isParsed[tensors.getIndex(name).?] = true;

    return .{
        .name = try std.fmt.allocPrint(arena, "{s}{s}", .{ prefix, header.layer }),
        .dtype = weight.dtype,
        .shape = shape,
        .weight_offset = start + weight.data_offsets[0],
        .weight_size = weight_size,
        .scale_offset = start + scale.data_offsets[0],
        .midpoint_offset = midpoint_offset,
        .global_scale = global_scale,
        .scheme = scheme,
    };
}

// -------------------------------------------------------------------------------------
// TESTS

test "safetensors: parseJson" {
    const json =
        \\{"__metadata__":{"format":"pt"},
        \\"fc.weight":{"dtype":"U8","shape":[2,8],"data_offsets":[0,16]},
        \\"fc.weight_scale":{"dtype":"F8_E4M3","shape":[2,1],"data_offsets":[16,18]},
        \\"fc.weight_scale_2":{"dtype":"F32","shape":[],"data_offsets":[18,22]},
        \\"fc.bias":{"dtype":"F32","shape":[2],"data_offsets":[22,30]}}
    ;
    const data = @as([16]u8, @splat(0x7A)) // fc.weight
        ++ [_]u8{ 0x38, 0x30 } // fc.weight_scale
        ++ [_]u8{ 0x00, 0x00, 0x00, 0x40 } // fc.weight_scale_2 = 2.0
        ++ @as([8]u8, @splat(0)); // fc.bias
    const size: [8]u8 = @bitCast(std.mem.nativeToLittle(u64, json.len));
    const map = &size ++ json ++ &data;

    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const layers = try parseJson(map, arena.allocator());
    const start = 8 + json.len;

    try std.testing.expectEqual(
        2,
        layers.len,
    ); // scale + global scale are merged in, __metadata__ skipped

    const fc = layers[0];
    try std.testing.expectEqualStrings("fc.weight", fc.name);
    try std.testing.expectEqual(.nvfp4, fc.scheme.?);
    try std.testing.expectEqualSlices(u64, &.{ 2, 16 }, fc.shape); // 2 weights per packed byte
    try std.testing.expectEqual(start + 0, fc.weight_offset);
    try std.testing.expectEqual(16, fc.weight_size);
    try std.testing.expectEqual(start + 16, fc.scale_offset);
    try std.testing.expectEqual(2.0, fc.global_scale);

    const bias = layers[1];
    try std.testing.expectEqualStrings("fc.bias", bias.name);
    try std.testing.expectEqual(.f32, bias.scheme.?);
    try std.testing.expectEqualSlices(u64, &.{2}, bias.shape);
    try std.testing.expectEqual(start + 22, bias.weight_offset);
    try std.testing.expectEqual(8, bias.weight_size);
}
