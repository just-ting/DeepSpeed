import os
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def get_time_columns(df):
    start_col = 'Start (ms)' if 'Start (ms)' in df.columns else 'Start (ns)'
    dur_col = 'Duration (ms)' if 'Duration (ms)' in df.columns else 'Duration (ns)'
    return start_col, dur_col

def find_first_overlap(df_transfer, df_compute):
    """
    掃描尋找第一個 Compute 與 Transfer 重疊的時間點
    重疊條件：A的開始 < B的結束 且 B的開始 < A的結束
    """
    for _, c_row in df_compute.iterrows():
        c_start = c_row['Start (ms)']
        c_end = c_start + c_row['Duration (ms)']

        # 找出與當前 Compute 重疊的 Transfer
        overlaps = df_transfer[
            (df_transfer['Start (ms)'] < c_end) & 
            ((df_transfer['Start (ms)'] + df_transfer['Duration (ms)']) > c_start)
        ]

        if not overlaps.empty:
            # 找到重疊了！取這對重疊事件中，較早開始的那個時間點作為起點
            t_start = overlaps.iloc[0]['Start (ms)']
            # 稍微往前推 0.5ms，讓圖表邊緣不要切得太死，畫面會更好看
            return min(c_start, t_start) - 0.5 
            
    return None # 如果完全沒有重疊

def process_and_plot(ax, csv_path, bs, duration_ms):
    if not os.path.exists(csv_path):
        ax.text(0.5, 0.5, f"File not found:\n{csv_path}", ha='center', va='center')
        ax.set_title(f"Batch Size = {bs}", loc='left')
        return

    df = pd.read_csv(csv_path)
    start_col, dur_col = get_time_columns(df)
    
    # 單位轉換
    if 'ns' in start_col:
        df['Start (ms)'] = df[start_col] / 1e6
        df['Duration (ms)'] = df[dur_col] / 1e6
        start_col, dur_col = 'Start (ms)', 'Duration (ms)'

    # 1. 略過巨大的 Prefill 階段，將焦點放在 Decode 階段
    prefill_event = df.loc[df[dur_col].idxmax()]
    prefill_end_time = prefill_event[start_col] + prefill_event[dur_col]
    df_focus = df[df[start_col] > prefill_end_time].copy()

    if df_focus.empty:
        df_focus = df.copy()

    # 分離 Transfer 與 Compute
    is_transfer = df_focus['Name'].str.contains('memcpy|copy', case=False, na=False)
    df_transfer = df_focus[is_transfer].copy()
    df_compute = df_focus[~is_transfer].copy()

    # 2. 自動尋找第一個重疊點
    overlap_start = find_first_overlap(df_transfer, df_compute)

    if overlap_start is not None:
        global_start = overlap_start
        
    else:
        # 【殘酷的現實】如果 BS=1 真的完全沒有重疊 (Strictly Sequential)
        # 則退而求其次，從 Decode 階段的第一個 Compute 開始畫
        global_start = df_compute['Start (ms)'].min() if not df_compute.empty else df_focus['Start (ms)'].min()
        title_suffix = "(NO OVERLAP DETECTED - Aligned to Decode Start)"

    # 3. Windows
    df_window = df_focus[(df_focus[start_col] >= global_start) & 
                         (df_focus[start_col] <= global_start + duration_ms)].copy()

    # 歸零 X 軸
    df_window['Start (ms)'] = df_window[start_col] - global_start

    df_transfer_win = df_window[df_window['Name'].str.contains('memcpy|copy', case=False, na=False)]
    df_compute_win = df_window[~df_window['Name'].str.contains('memcpy|copy', case=False, na=False)]

    # 4. 100% 真實比例繪圖 (不再做強制拉寬)
    for _, row in df_transfer_win.iterrows():
        ax.add_patch(patches.Rectangle((row['Start (ms)'], 0), row['Duration (ms)'], 0.6, 
                                       facecolor="#d62728", edgecolor="none", alpha=0.8))
        
    for _, row in df_compute_win.iterrows():
        ax.add_patch(patches.Rectangle((row['Start (ms)'], 1), row['Duration (ms)'], 0.6, 
                                       facecolor="#1f77b4", edgecolor="none", alpha=0.8))

    ax.set_ylim(-0.2, 1.8)
    ax.set_xlim(0, duration_ms)
    ax.set_yticks([0.3, 1.3])
    ax.set_yticklabels(['Transfer\n(HtoD/DtoH)', 'Compute\n(Kernels)'])
    
    # 根據是否有偵測到 Overlap 改變標題顏色
    title_color = 'black' if overlap_start is not None else 'red'
    ax.set_title(f"Batch Size = {bs}", loc='left', fontweight='bold', fontsize=11, color=title_color)
    ax.grid(True, axis='x', linestyle='--', alpha=0.5)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv_name', type=str, default="trace_weight_offload_cpu.csv")
    parser.add_argument('--duration', type=float, default=5.0, help="Snapshot ? ms") 
    args = parser.parse_args()

    base_dir = "."
    batch_sizes = [1, 4, 8]
    
    fig, axes = plt.subplots(nrows=len(batch_sizes), ncols=1, figsize=(10, 8), sharex=True)
    
    for ax, bs in zip(axes, batch_sizes):
        csv_path = os.path.join(base_dir, f"batch_size_{bs}", args.csv_name)
        process_and_plot(ax, csv_path, bs, args.duration)

    axes[-1].set_xlabel("Time (ms)", fontsize=12)
    fig.suptitle(f"Overlap Analysis ({args.duration}ms Window): INT4 Weight offload (CPU)", fontsize=14, y=0.96)
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    out_filename = f"{args.csv_name.replace('.csv', '')}.png"
    plt.savefig(out_filename, dpi=300)
    print(f"Saved as {out_filename}")

if __name__ == "__main__":
    main()