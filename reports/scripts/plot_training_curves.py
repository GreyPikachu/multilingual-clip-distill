import re
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

LOG_PATH = "/Users/test/.gemini/antigravity-cli/brain/e8ac12fe-b784-4374-af2d-6fb88ebda74a/.system_generated/tasks/task-2551.log"

# Destination directories
PROJECT_BASE = "/Users/test/Personal Life/5 семестр/ОМО - Основы машинного обучения/Проект - Recall/reports/charts"

DIRS = [
    os.path.join(PROJECT_BASE, "1_Отдельные_эпохи"),
    os.path.join(PROJECT_BASE, "2_Объединенные_прогрессии"),
]

for d in DIRS:
    os.makedirs(d, exist_ok=True)

def parse_log(log_path):
    with open(log_path, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()
    
    # Regex for step entries: Epoch 1/4: ... | 25/432 [..., loss=1.3666, cos=0.0356]
    step_pattern = re.compile(r'Epoch\s+(\d+)/\d+:\s+\d+%\|[^|]*\|\s+(\d+)/(\d+)\s+\[[^\]]*?loss=([0-9.]+),\s+cos=([0-9.]+)\]')
    
    steps_data = {} # epoch -> dict of step -> (loss, cos)
    for m in step_pattern.finditer(content):
        ep = int(m.group(1))
        step = int(m.group(2))
        loss = float(m.group(4))
        cos = float(m.group(5))
        if ep not in steps_data:
            steps_data[ep] = {}
        steps_data[ep][step] = (loss, cos)
        
    val_pattern = re.compile(r'Epoch\s+(\d+)/\d+\s+-\s+Train Loss:\s+([0-9.]+),\s+Train Cos:\s+([0-9.]+)\s+\|\s+Val Loss:\s+([0-9.]+),\s+Val Cos:\s+([0-9.]+),\s+Val MSE:\s+([0-9.]+)')
    val_data = {}
    for m in val_pattern.finditer(content):
        ep = int(m.group(1))
        val_data[ep] = {
            'train_loss': float(m.group(2)),
            'train_cos': float(m.group(3)),
            'val_loss': float(m.group(4)),
            'val_cos': float(m.group(5)),
            'val_mse': float(m.group(6))
        }
        
    return steps_data, val_data

def smooth(scalars, weight=0.85):
    last = scalars[0]
    smoothed = []
    for point in scalars:
        smoothed_val = last * weight + (1 - weight) * point
        smoothed.append(smoothed_val)
        last = smoothed_val
    return smoothed

def generate_all_charts():
    steps_data, val_data = parse_log(LOG_PATH)
    print(f"Parsed epochs: {list(steps_data.keys())}")
    print(f"Validation summaries: {val_data}")
    
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

    # 1. Individual Epochs (1, 2, 3, and 4 if ready)
    for ep, steps_dict in steps_data.items():
        sorted_steps = sorted(steps_dict.keys())
        if len(sorted_steps) < 10:
            continue
        losses = [steps_dict[s][0] for s in sorted_steps]
        cosines = [steps_dict[s][1] for s in sorted_steps]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), dpi=150)
        fig.suptitle(f"Recall Distillation — Эпоха {ep}/4 Динамика (CUDA RTX 3060, Batch=128)", fontsize=14, fontweight='bold', y=0.98)
        
        # Loss plot
        ax1.plot(sorted_steps, losses, color='#ff9999', alpha=0.35, label='Raw Loss')
        ax1.plot(sorted_steps, smooth(losses), color='#d62728', linewidth=2.5, label='Smoothed Loss (0.8 Align + 0.2 InfoNCE)')
        ax1.set_title(f"Функция потерь (Loss) — Эпоха {ep}", fontsize=12, fontweight='bold')
        ax1.set_xlabel("Батч (128 примеров/шаг)")
        ax1.set_ylabel("Total Loss")
        ax1.grid(True, linestyle='--', alpha=0.6)
        
        # Annotate validation loss if exists
        if ep in val_data:
            ax1.axhline(y=val_data[ep]['val_loss'], color='#2ca02c', linestyle='--', linewidth=2, label=f"Val Loss: {val_data[ep]['val_loss']:.4f}")
        ax1.legend(loc='upper right')
        
        # Cosine plot
        ax2.plot(sorted_steps, cosines, color='#99ccff', alpha=0.35, label='Raw Cosine')
        ax2.plot(sorted_steps, smooth(cosines), color='#1f77b4', linewidth=2.5, label='Smoothed Cosine vs CLIP')
        if ep in val_data:
            v_cos = val_data[ep]['val_cos']
            ax2.axhline(y=v_cos, color='#2ca02c', linestyle='--', linewidth=2, label=f"Val Cos Sim: {v_cos:.4f}")
            ax2.scatter([sorted_steps[-1]], [v_cos], color='#2ca02c', s=80, zorder=5)
            
        ax2.set_title(f"Семантическое сходство с Teacher CLIP (cos) — Эпоха {ep}", fontsize=12, fontweight='bold')
        ax2.set_xlabel("Батч (128 примеров/шаг)")
        ax2.set_ylabel("Косинусное сходство (cos sim)")
        ax2.grid(True, linestyle='--', alpha=0.6)
        ax2.legend(loc='lower right')
        
        plt.tight_layout()
        
        fname = f"Эпоха_{ep}.png"
        target_p = os.path.join(PROJECT_BASE, "1_Отдельные_эпохи", fname)
        plt.savefig(target_p, bbox_inches='tight')
        print(f"Saved: {target_p}")
        plt.close()

    # Helper function for combined progression charts
    def plot_combined_epochs(epochs_list, out_filename, title_text):
        all_steps = []
        all_losses = []
        all_cosines = []
        epoch_boundaries = []
        
        global_step = 0
        for ep in epochs_list:
            if ep not in steps_data:
                continue
            s_dict = steps_data[ep]
            sorted_s = sorted(s_dict.keys())
            if sorted_s:
                epoch_boundaries.append((global_step, ep))
            for s in sorted_s:
                global_step += 1
                all_steps.append(global_step)
                all_losses.append(s_dict[s][0])
                all_cosines.append(s_dict[s][1])
                
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10), dpi=150, sharex=True)
        fig.suptitle(title_text, fontsize=15, fontweight='bold')
        
        # Loss
        ax1.plot(all_steps, all_losses, color='#ff9999', alpha=0.3, label='Batch Loss')
        if len(all_losses) > 5:
            ax1.plot(all_steps, smooth(all_losses, weight=0.9), color='#d62728', linewidth=2.5, label='Сглаженный Loss (0.8 Align + 0.2 InfoNCE)')
        ax1.set_ylabel("Total Loss", fontsize=12)
        ax1.set_title("Сходимость функции потерь по батчам", fontsize=13, fontweight='bold')
        ax1.grid(True, linestyle='--', alpha=0.6)
        ax1.legend(loc='upper right')
        
        # Cosine
        ax2.plot(all_steps, all_cosines, color='#99ccff', alpha=0.3, label='Batch Cosine')
        if len(all_cosines) > 5:
            ax2.plot(all_steps, smooth(all_cosines, weight=0.9), color='#1f77b4', linewidth=2.5, label='Сглаженный Косинус')
        ax2.set_ylabel("Косинусное сходство (cos)", fontsize=12)
        ax2.set_xlabel("Сквозной глобальный шаг (128 примеров/шаг)", fontsize=12)
        ax2.set_title("Семантическое выравнивание со скрытым пространством CLIP", fontsize=13, fontweight='bold')
        ax2.grid(True, linestyle='--', alpha=0.6)
        
        # Boundary lines
        for b_step, ep in epoch_boundaries:
            if b_step > 0:
                ax1.axvline(x=b_step, color='purple', linestyle=':', linewidth=1.5)
                ax2.axvline(x=b_step, color='purple', linestyle=':', linewidth=1.5)
                ax1.text(b_step + 4, max(all_losses)*0.92, f"Старт Эпохи {ep}", color='purple', fontweight='bold', fontsize=11)
                ax2.text(b_step + 4, min(all_cosines) + 0.05, f"Старт Эпохи {ep}", color='purple', fontweight='bold', fontsize=11)
                
        # Val markers
        for ep in epochs_list:
            if ep in val_data:
                vinfo = val_data[ep]
                ep_end_step = ep * 432
                ax1.scatter([ep_end_step], [vinfo['val_loss']], color='darkgreen', s=110, zorder=5, marker='X')
                ax1.annotate(f"Эпоха {ep} Val Loss: {vinfo['val_loss']:.4f}", (ep_end_step, vinfo['val_loss']), textcoords="offset points", xytext=(-50, 15), fontweight='bold', color='darkgreen')
                
                ax2.scatter([ep_end_step], [vinfo['val_cos']], color='darkgreen', s=110, zorder=5, marker='X')
                ax2.annotate(f"Эпоха {ep} Val Cos: {vinfo['val_cos']:.4f}", (ep_end_step, vinfo['val_cos']), textcoords="offset points", xytext=(-50, -20), fontweight='bold', color='darkgreen')

        ax2.legend(loc='lower right')
        plt.tight_layout()
        
        target_p = os.path.join(PROJECT_BASE, "2_Объединенные_прогрессии", out_filename)
        plt.savefig(target_p, bbox_inches='tight')
        print(f"Saved: {target_p}")
        plt.close()

    # Generate Combination 1-2
    if 1 in steps_data and 2 in steps_data:
        plot_combined_epochs([1, 2], "Прогрессия_1-2.png", "Recall Distillation — Прогрессия обучения: Эпохи 1 и 2")
        
    # Generate Combination 1-2-3
    if 1 in steps_data and 2 in steps_data and 3 in steps_data:
        plot_combined_epochs([1, 2, 3], "Прогрессия_1-2-3.png", "Recall Distillation — Прогрессия обучения: Эпохи 1, 2 и 3")
        
    # Generate Combination 1-2-3-4 if 4 is ready
    if 1 in steps_data and 2 in steps_data and 3 in steps_data and 4 in steps_data:
        if len(steps_data[4]) >= 400 or 4 in val_data:
            plot_combined_epochs([1, 2, 3, 4], "Прогрессия_1-2-3-4_Финальный.png", "Recall Distillation — Полная 4-Эпоховая Прогрессия (1-2-3-4)")

if __name__ == '__main__':
    generate_all_charts()
