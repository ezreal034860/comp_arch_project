"""
Generate DRAMSim3 memory traces for CNN convolution layers.

Modes:
  tiled   - Tiled conv DRAM traffic (default, matches accelerator/GPU tiling)
  direct  - Naive direct conv element-level accesses (use small layers only)
  im2col  - im2col buffer fill + GEMM-style reads
"""

import argparse
import json
import os
from typing import Callable, Dict, List, Optional, Tuple

CACHE_LINE_SIZE = 64
ISSUE_RATE = 8

BASE_INPUT = 0x10000000
BASE_WEIGHT = 0x20000000
BASE_OUTPUT = 0x30000000
BASE_IM2COL = 0x40000000


class TraceWriter:
    def __init__(self, issue_rate: int = ISSUE_RATE):
        self.issue_rate = issue_rate
        self.req_count = 0
        self.max_cycle = 0
        self._lines: List[str] = []

    def emit(self, byte_addr: int, is_write: bool) -> None:
        cycle = self.req_count // self.issue_rate
        op = "WRITE" if is_write else "READ"
        cl_addr = byte_addr & ~(CACHE_LINE_SIZE - 1)
        self._lines.append(f"{hex(cl_addr)} {op} {cycle}\n")
        self.req_count += 1
        if cycle > self.max_cycle:
            self.max_cycle = cycle

    def write(self, path: str) -> None:
        with open(path, "w") as f:
            f.writelines(self._lines)


def load_layer_preset(name: str, config_path: str) -> Dict:
    with open(config_path, "r") as f:
        presets = json.load(f)
    if name not in presets:
        raise KeyError(f"Layer preset '{name}' not found in {config_path}")
    return presets[name]


def conv_output_size(h: int, w: int, kh: int, kw: int, stride: int, pad: int) -> Tuple[int, int]:
    h_out = (h + 2 * pad - kh) // stride + 1
    w_out = (w + 2 * pad - kw) // stride + 1
    return h_out, w_out


class ConvLayer:
    def __init__(
        self,
        n: int = 1,
        cin: int = 3,
        cout: int = 64,
        h: int = 224,
        w: int = 224,
        kh: int = 3,
        kw: int = 3,
        stride: int = 1,
        pad: int = 0,
        dtype_bytes: int = 4,
        layout: str = "nchw",
        tile_oh: int = 16,
        tile_ow: int = 16,
        tile_co: int = 32,
        tile_ci: int = 32,
    ):
        self.n = n
        self.cin = cin
        self.cout = cout
        self.h = h
        self.w = w
        self.kh = kh
        self.kw = kw
        self.stride = stride
        self.pad = pad
        self.dtype_bytes = dtype_bytes
        self.layout = layout.lower()
        self.tile_oh = tile_oh
        self.tile_ow = tile_ow
        self.tile_co = tile_co
        self.tile_ci = tile_ci
        self.h_out, self.w_out = conv_output_size(h, w, kh, kw, stride, pad)

    def input_addr(self, n: int, c: int, h: int, w: int) -> int:
        if self.layout == "nchw":
            offset = (
                n * self.cin * self.h * self.w
                + c * self.h * self.w
                + h * self.w
                + w
            )
        else:
            offset = (
                n * self.h * self.w * self.cin
                + h * self.w * self.cin
                + w * self.cin
                + c
            )
        return BASE_INPUT + offset * self.dtype_bytes

    def weight_addr(self, co: int, ci: int, kh: int, kw: int) -> int:
        offset = (
            co * self.cin * self.kh * self.kw
            + ci * self.kh * self.kw
            + kh * self.kw
            + kw
        )
        return BASE_WEIGHT + offset * self.dtype_bytes

    def output_addr(self, n: int, c: int, h: int, w: int) -> int:
        if self.layout == "nchw":
            offset = (
                n * self.cout * self.h_out * self.w_out
                + c * self.h_out * self.w_out
                + h * self.w_out
                + w
            )
        else:
            offset = (
                n * self.h_out * self.w_out * self.cout
                + h * self.w_out * self.cout
                + w * self.cout
                + c
            )
        return BASE_OUTPUT + offset * self.dtype_bytes

    def im2col_addr(self, row: int, col: int) -> int:
        return BASE_IM2COL + (row * self.h_out * self.w_out + col) * self.dtype_bytes


def emit_sequential_region(
    writer: TraceWriter,
    addrs: List[int],
    is_write: bool,
    dedupe: bool = True,
) -> None:
    """Emit cache-line accesses in address order for better row-buffer locality."""
    if dedupe:
        seen = set()
        unique = []
        for addr in sorted(addrs):
            cl = addr & ~(CACHE_LINE_SIZE - 1)
            if cl not in seen:
                seen.add(cl)
                unique.append(cl)
        for cl in unique:
            writer.emit(cl, is_write)
    else:
        for addr in sorted(addrs):
            writer.emit(addr, is_write)


def generate_tiled_trace(layer: ConvLayer, writer: TraceWriter) -> None:
    """
    Tiled convolution DRAM traffic model.
    For each output tile, load input/weight tiles from DRAM, then write output tile.
    Matches on-chip buffer tiling used by GPUs and CNN accelerators.
    """
    for n in range(layer.n):
        for co0 in range(0, layer.cout, layer.tile_co):
            co_end = min(co0 + layer.tile_co, layer.cout)
            for oh0 in range(0, layer.h_out, layer.tile_oh):
                oh_end = min(oh0 + layer.tile_oh, layer.h_out)
                for ow0 in range(0, layer.w_out, layer.tile_ow):
                    ow_end = min(ow0 + layer.tile_ow, layer.w_out)

                    ih_start = oh0 * layer.stride - layer.pad
                    iw_start = ow0 * layer.stride - layer.pad
                    ih_end = (oh_end - 1) * layer.stride + layer.kh - layer.pad
                    iw_end = (ow_end - 1) * layer.stride + layer.kw - layer.pad

                    for ci0 in range(0, layer.cin, layer.tile_ci):
                        ci_end = min(ci0 + layer.tile_ci, layer.cin)

                        input_addrs = []
                        for ci in range(ci0, ci_end):
                            for ih in range(ih_start, ih_end):
                                if ih < 0 or ih >= layer.h:
                                    continue
                                for iw in range(iw_start, iw_end):
                                    if iw < 0 or iw >= layer.w:
                                        continue
                                    input_addrs.append(layer.input_addr(n, ci, ih, iw))
                        emit_sequential_region(writer, input_addrs, is_write=False)

                        weight_addrs = []
                        for co in range(co0, co_end):
                            for ci in range(ci0, ci_end):
                                for kh in range(layer.kh):
                                    for kw in range(layer.kw):
                                        weight_addrs.append(
                                            layer.weight_addr(co, ci, kh, kw)
                                        )
                        emit_sequential_region(writer, weight_addrs, is_write=False)

                    output_addrs = []
                    for co in range(co0, co_end):
                        for oh in range(oh0, oh_end):
                            for ow in range(ow0, ow_end):
                                output_addrs.append(layer.output_addr(n, co, oh, ow))
                    emit_sequential_region(writer, output_addrs, is_write=True)


def generate_direct_trace(layer: ConvLayer, writer: TraceWriter) -> None:
    """Naive direct convolution: per-output MAC loop with element-level DRAM refs."""
    for n in range(layer.n):
        for co in range(layer.cout):
            for oh in range(layer.h_out):
                for ow in range(layer.w_out):
                    for ci in range(layer.cin):
                        for kh in range(layer.kh):
                            for kw in range(layer.kw):
                                ih = oh * layer.stride + kh - layer.pad
                                iw = ow * layer.stride + kw - layer.pad
                                if 0 <= ih < layer.h and 0 <= iw < layer.w:
                                    writer.emit(layer.input_addr(n, ci, ih, iw), False)
                                writer.emit(layer.weight_addr(co, ci, kh, kw), False)
                    writer.emit(layer.output_addr(n, co, oh, ow), True)


def generate_im2col_trace(layer: ConvLayer, writer: TraceWriter) -> None:
    """
    im2col + GEMM DRAM model per spatial tile.
    Phase 1: gather input patches into im2col buffer (READ input, WRITE im2col)
    Phase 2: GEMM reads im2col + weights, writes output
    """
    k_rows = layer.cin * layer.kh * layer.kw

    for n in range(layer.n):
        for oh0 in range(0, layer.h_out, layer.tile_oh):
            oh_end = min(oh0 + layer.tile_oh, layer.h_out)
            for ow0 in range(0, layer.w_out, layer.tile_ow):
                ow_end = min(ow0 + layer.tile_ow, layer.w_out)
                tile_cols = (oh_end - oh0) * (ow_end - ow0)
                ow_span = ow_end - ow0

                col_idx = 0
                for oh in range(oh0, oh_end):
                    for ow in range(ow0, ow_end):
                        row_idx = 0
                        for ci in range(layer.cin):
                            for kh in range(layer.kh):
                                for kw in range(layer.kw):
                                    ih = oh * layer.stride + kh - layer.pad
                                    iw = ow * layer.stride + kw - layer.pad
                                    dst = layer.im2col_addr(row_idx, col_idx)
                                    if 0 <= ih < layer.h and 0 <= iw < layer.w:
                                        writer.emit(layer.input_addr(n, ci, ih, iw), False)
                                        writer.emit(dst, True)
                                    row_idx += 1
                        col_idx += 1

                for co0 in range(0, layer.cout, layer.tile_co):
                    co_end = min(co0 + layer.tile_co, layer.cout)
                    for co in range(co0, co_end):
                        for col in range(tile_cols):
                            for row in range(k_rows):
                                writer.emit(layer.im2col_addr(row, col), False)
                                ci = row // (layer.kh * layer.kw)
                                rem = row % (layer.kh * layer.kw)
                                kh = rem // layer.kw
                                kw = rem % layer.kw
                                writer.emit(layer.weight_addr(co, ci, kh, kw), False)
                            oh = oh0 + col // ow_span
                            ow = ow0 + col % ow_span
                            writer.emit(layer.output_addr(n, co, oh, ow), True)


GENERATORS: Dict[str, Callable[[ConvLayer, TraceWriter], None]] = {
    "tiled": generate_tiled_trace,
    "direct": generate_direct_trace,
    "im2col": generate_im2col_trace,
}


def estimate_direct_requests(layer: ConvLayer) -> int:
    per_output = layer.cin * layer.kh * layer.kw * 2 + 1
    return layer.n * layer.cout * layer.h_out * layer.w_out * per_output


def generate_conv_trace(
    layer: ConvLayer,
    impl: str,
    output_dir: str,
    name: str,
) -> Tuple[str, str]:
    if impl not in GENERATORS:
        raise ValueError(f"Unknown impl '{impl}', choose from {list(GENERATORS)}")

    if impl == "direct":
        est = estimate_direct_requests(layer)
        if est > 10_000_000:
            raise ValueError(
                f"Direct mode would generate ~{est:,} requests. "
                "Use impl=tiled or a smaller layer (e.g. small_conv)."
            )

    os.makedirs(output_dir, exist_ok=True)
    trace_path = os.path.join(output_dir, f"conv_{name}.trace")
    meta_path = os.path.join(output_dir, f"conv_{name}.meta.json")

    writer = TraceWriter()
    GENERATORS[impl](layer, writer)
    writer.write(trace_path)

    meta = {
        "name": name,
        "impl": impl,
        "layout": layer.layout,
        "dtype_bytes": layer.dtype_bytes,
        "n": layer.n,
        "cin": layer.cin,
        "cout": layer.cout,
        "h": layer.h,
        "w": layer.w,
        "kh": layer.kh,
        "kw": layer.kw,
        "stride": layer.stride,
        "pad": layer.pad,
        "h_out": layer.h_out,
        "w_out": layer.w_out,
        "tile_oh": layer.tile_oh,
        "tile_ow": layer.tile_ow,
        "tile_co": layer.tile_co,
        "tile_ci": layer.tile_ci,
        "num_requests": writer.req_count,
        "max_issue_cycle": writer.max_cycle,
        "recommended_sim_cycles": writer.max_cycle + 2_000_000,
        "trace_file": trace_path,
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"[*] Conv trace: {trace_path}")
    print(f"    impl={impl}, requests={writer.req_count:,}, max_cycle={writer.max_cycle:,}")
    return trace_path, meta_path


def build_layer_from_args(args: argparse.Namespace) -> ConvLayer:
    if args.preset:
        preset = load_layer_preset(args.preset, args.config)
        return ConvLayer(
            n=preset.get("n", 1),
            cin=preset["cin"],
            cout=preset["cout"],
            h=preset["h"],
            w=preset["w"],
            kh=preset["kh"],
            kw=preset["kw"],
            stride=preset.get("stride", 1),
            pad=preset.get("pad", 0),
            dtype_bytes=args.dtype_bytes,
            layout=args.layout,
            tile_oh=preset.get("tile_oh", args.tile_oh),
            tile_ow=preset.get("tile_ow", args.tile_ow),
            tile_co=preset.get("tile_co", args.tile_co),
            tile_ci=preset.get("tile_ci", args.tile_ci),
        )
    if not all([args.cin, args.cout, args.h, args.w]):
        raise ValueError("Either --preset or full layer dims (--cin --cout --h --w) required")
    return ConvLayer(
        n=args.n,
        cin=args.cin,
        cout=args.cout,
        h=args.h,
        w=args.w,
        kh=args.kh,
        kw=args.kw,
        stride=args.stride,
        pad=args.pad,
        dtype_bytes=args.dtype_bytes,
        layout=args.layout,
        tile_oh=args.tile_oh,
        tile_ow=args.tile_ow,
        tile_co=args.tile_co,
        tile_ci=args.tile_ci,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CNN convolution DRAM traces")
    parser.add_argument("--preset", type=str, help="Layer preset name from configs/cnn_layers.json")
    parser.add_argument("--config", type=str, default="configs/cnn_layers.json")
    parser.add_argument("--impl", type=str, default="tiled", choices=["tiled", "direct", "im2col"])
    parser.add_argument("--name", type=str, default=None, help="Output trace name (default: preset or custom)")
    parser.add_argument("-d", "--dir", type=str, default="traces/conv", help="Output directory")
    parser.add_argument("--layout", type=str, default="nchw", choices=["nchw", "nhwc"])
    parser.add_argument("--dtype-bytes", type=int, default=4, choices=[2, 4])

    parser.add_argument("--n", type=int, default=1)
    parser.add_argument("--cin", type=int, default=None)
    parser.add_argument("--cout", type=int, default=None)
    parser.add_argument("--h", type=int, default=None)
    parser.add_argument("--w", type=int, default=None)
    parser.add_argument("--kh", type=int, default=3)
    parser.add_argument("--kw", type=int, default=3)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--pad", type=int, default=0)
    parser.add_argument("--tile-oh", type=int, default=16)
    parser.add_argument("--tile-ow", type=int, default=16)
    parser.add_argument("--tile-co", type=int, default=32)
    parser.add_argument("--tile-ci", type=int, default=32)

    args = parser.parse_args()
    layer = build_layer_from_args(args)
    name = args.name or args.preset or "custom"
    out_dir = os.path.join(args.dir, name)
    generate_conv_trace(layer, args.impl, out_dir, name)


if __name__ == "__main__":
    main()
