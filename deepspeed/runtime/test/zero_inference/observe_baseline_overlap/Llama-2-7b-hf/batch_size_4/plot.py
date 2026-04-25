import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path


# 執行 
# nsys stats --report cuda_gpu_trace \
#     --format csv \ 
#     --timeunit ms \ 
#     --output trace_XXXXXXXXXXX \ 
#     XXXXXXXXXXX.nsys-rep
# 後，讀 trace_XXXXXXXXXXX.csv
input_csv = "trace_weight_offload_disk_and_kv_offload.csv"
df = pd.read_csv(input_csv)
output_png = f"{Path(input_csv).stem}.png"

# 從 Nsight system 中挑出一段，單位: ms
# "trace_weight_offload_cpu.csv" 24760 24765
# "trace_weight_offload_cpu_and_kv_offload" 24754 24759
# "trace_weight_offload_disk.csv" 73090 73095
# "trace_weight_offload_disk_and_kv_offload.csv" 72949 72950
TIME_WINDOW_START = 72949
TIME_WINDOW_END = 72950

mask = (df['Start (ms)'] >= TIME_WINDOW_START) & (df['Start (ms)'] <= TIME_WINDOW_END)
df_window = df[mask].copy()

transfer_blocks = []
compute_blocks = []

for index, row in df_window.iterrows():
    start_time = row['Start (ms)'] - TIME_WINDOW_START # 歸零，讓 X 軸從 0 開始
    duration = row['Duration (ms)']
    name = str(row['Name'])
    
    if "memcpy" in name.lower():
        transfer_blocks.append((start_time, duration))
    else:
        compute_blocks.append((start_time, duration))

data = {
    "Transfer (HtoD / DtoH)": transfer_blocks,
    "GPU Compute (Kernels)": compute_blocks
}

plt.rcParams.update({
    "font.size": 12,
    "font.family": "serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig, ax = plt.subplots(figsize=(10, 3.5))
colors = {"Transfer (HtoD / DtoH)": "#d62728", "GPU Compute (Kernels)": "#1f77b4"}
y_labels = list(data.keys())

for i, (category, blocks) in enumerate(data.items()):
    for block in blocks:
        start, duration = block
        ax.add_patch(
            patches.Rectangle(
                (start, i - 0.2), 
                duration,        
                0.4,             
                facecolor=colors[category],
                edgecolor="none", 
                alpha=0.9
            )
        )

ax.set_yticks(range(len(y_labels)))
ax.set_yticklabels(y_labels)
ax.set_xlim(0, TIME_WINDOW_END - TIME_WINDOW_START)
ax.set_ylim(-0.5, 1.5)
ax.set_xlabel("Time (ms)")
ax.set_title("Timeline of GPU Compute vs Memory Transfer", pad=15)

ax.xaxis.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.savefig(output_png, dpi=300)
print(f"Saved as {output_png}")
# plt.show()