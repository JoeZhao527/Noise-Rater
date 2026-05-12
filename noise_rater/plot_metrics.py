import io
import math
import sys

import matplotlib.pyplot as plt
import pandas as pd

CSV_DATA = """"""


def plot_experiment(csv_data, output_path, ema_span=10):
    df = pd.read_csv(io.StringIO(csv_data))
    x_axis = df["meta_step"]
    y_metrics = [col for col in df.columns if col != "meta_step"]
    num_metrics = len(y_metrics)

    cols = min(4, num_metrics)
    rows = math.ceil(num_metrics / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
    fig.suptitle("noise_DiT-S-2_20260314_1938_1c89767a", fontsize=12, y=1.02)

    if num_metrics == 1:
        axes_flat = [axes]
    else:
        axes_flat = axes.flatten()

    for i, metric in enumerate(y_metrics):
        ax = axes_flat[i]
        ax.plot(x_axis, df[metric], alpha=0.3, linewidth=1.0, label="Raw")
        ema_data = df[metric].ewm(span=ema_span, adjust=False).mean()
        ax.plot(x_axis, ema_data, linewidth=1.5, color='red', label=f"EMA (span={ema_span})")
        ax.set_title(metric, fontsize=11)
        ax.set_xlabel("meta_step", fontsize=9)
        ax.set_ylabel(metric, fontsize=9)
        ax.grid(True, linestyle='--', alpha=0.7)
        ax.legend(fontsize=8, loc='best')

    for j in range(num_metrics, len(axes_flat)):
        fig.delaxes(axes_flat[j])

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    output_path = sys.argv[1] if len(sys.argv) > 1 else "./noise_rater/metrics_plot.png"
    ema_span = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    plot_experiment(CSV_DATA, output_path, ema_span=ema_span)
