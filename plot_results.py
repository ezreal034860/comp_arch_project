import json
import os
import argparse
import matplotlib.pyplot as plt
import numpy as np


def extract_metrics(json_path):
    """从 JSON 日志中提取延迟、功耗、带宽及 CNN 相关指标"""
    if not os.path.exists(json_path):
        print(f"[!] 警告: 找不到文件 {json_path}")
        return {
            "latency": 0, "power": 0, "bandwidth": 0,
            "row_hit_rate": 0, "act_cmds": 0, "total_energy": 0,
            "read_cmds": 0, "write_cmds": 0, "cycles": 0,
        }

    with open(json_path, "r") as f:
        data = json.load(f)

    pwr, bw, read_cmds, lat_sum = 0.0, 0.0, 0, 0.0
    read_row_hits, act_cmds, total_energy, write_cmds, cycles = 0, 0, 0.0, 0, 0

    for ch_data in data.values():
        pwr += ch_data.get("average_power", 0.0)
        bw += ch_data.get("average_bandwidth", 0.0)
        reads = ch_data.get("num_read_cmds", 0)
        writes = ch_data.get("num_write_cmds", 0)
        read_cmds += reads
        write_cmds += writes
        read_row_hits += ch_data.get("num_read_row_hits", 0)
        act_cmds += ch_data.get("num_act_cmds", 0)
        total_energy += ch_data.get("total_energy", 0.0)
        cycles = max(cycles, ch_data.get("num_cycles", 0))
        if reads > 0:
            lat_sum += ch_data.get("average_read_latency", 0.0) * reads

    avg_latency = (lat_sum / read_cmds) if read_cmds > 0 else 0.0
    row_hit_rate = (read_row_hits / read_cmds * 100) if read_cmds > 0 else 0.0

    return {
        "latency": avg_latency,
        "power": pwr,
        "bandwidth": bw,
        "row_hit_rate": row_hit_rate,
        "act_cmds": act_cmds,
        "total_energy": total_energy,
        "read_cmds": read_cmds,
        "write_cmds": write_cmds,
        "cycles": cycles,
    }


def is_conv_run(name: str) -> bool:
    return name.startswith("conv_")


def build_title(name: str, conv_preset: str, conv_impl: str) -> str:
    if name == "stress":
        return "Performance Comparison (Random Stress Test)"
    if is_conv_run(name) and conv_preset:
        impl_label = conv_impl or "tiled"
        return f"CNN Conv Comparison ({conv_preset}, {impl_label})"
    return f"Performance Comparison (Linear Stream: {name})"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--size", type=str, required=True, help="实验标识或 stress")
    parser.add_argument("--conv-preset", type=str, default="", help="CNN layer preset name")
    parser.add_argument("--conv-impl", type=str, default="", help="CNN impl: tiled/direct/im2col")
    args = parser.parse_args()
    N = args.size

    path_ddr4 = f"results_ddr4/{N}/dramsim3.json"
    path_hbm2 = f"results_hbm2/{N}/dramsim3.json"
    output_dir = f"results_ddr4/{N}"

    print(f"[*] 正在解析模式: {N} 的实验数据...")
    d = extract_metrics(path_ddr4)
    h = extract_metrics(path_hbm2)

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle(build_title(N, args.conv_preset, args.conv_impl), fontsize=16, fontweight="bold")

    primary_metrics = [
        ("Average Latency (Cycles)", [d["latency"], h["latency"]]),
        ("System Power (mW)", [d["power"], h["power"]]),
        ("Utilized Bandwidth (GB/s)", [d["bandwidth"], h["bandwidth"]]),
    ]
    cnn_metrics = [
        ("Row Buffer Hit Rate (%)", [d["row_hit_rate"], h["row_hit_rate"]]),
        ("Activation Commands", [d["act_cmds"], h["act_cmds"]]),
        ("Total Energy (pJ)", [d["total_energy"], h["total_energy"]]),
    ]

    x = np.arange(2)
    width = 0.5
    colors = ["#4A90E2", "#F5A623"]
    labels = ["DDR4 Baseline", "HBM2"]

    for i, (title, data) in enumerate(primary_metrics):
        ax = axes[0, i]
        bars = ax.bar(x, data, width, color=colors)
        ax.set_title(title, fontsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=10)
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.bar_label(bars, padding=4, fmt="%.2f", fontsize=10)
        max_val = max(data)
        if max_val > 0:
            ax.set_ylim(0, max_val * 1.15)

    for i, (title, data) in enumerate(cnn_metrics):
        ax = axes[1, i]
        bars = ax.bar(x, data, width, color=colors)
        ax.set_title(title, fontsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=10)
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)
        if title.startswith("Total Energy"):
            ax.bar_label(bars, padding=4, fmt="%.0f", fontsize=9)
        else:
            ax.bar_label(bars, padding=4, fmt="%.2f", fontsize=10)
        max_val = max(data)
        if max_val > 0:
            ax.set_ylim(0, max_val * 1.15)

    plt.tight_layout()
    save_path = os.path.join(output_dir, f"comparison_{N}.png")
    plt.savefig(save_path, dpi=300)
    print(f"[+] 对比图表已保存至: {save_path}")

    summary_path = os.path.join(output_dir, f"summary_{N}.txt")
    with open(summary_path, "w") as f:
        f.write(f"Experiment: {N}\n")
        f.write(f"DDR4  latency={d['latency']:.2f}  power={d['power']:.2f}mW  bw={d['bandwidth']:.2f}GB/s\n")
        f.write(f"      row_hit={d['row_hit_rate']:.1f}%  act_cmds={d['act_cmds']}  energy={d['total_energy']:.0f}pJ\n")
        f.write(f"HBM2  latency={h['latency']:.2f}  power={h['power']:.2f}mW  bw={h['bandwidth']:.2f}GB/s\n")
        f.write(f"      row_hit={h['row_hit_rate']:.1f}%  act_cmds={h['act_cmds']}  energy={h['total_energy']:.0f}pJ\n")
        if d["bandwidth"] > 0:
            f.write(f"Bandwidth ratio (HBM2/DDR4): {h['bandwidth']/d['bandwidth']:.2f}x\n")
        if d["latency"] > 0:
            f.write(f"Latency ratio (HBM2/DDR4): {h['latency']/d['latency']:.2f}x\n")
    print(f"[+] 数值摘要已保存至: {summary_path}")


if __name__ == "__main__":
    main()
