#!/usr/bin/env python3
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

def generate_heatmap(results_path, png_f):
    df = pd.read_csv(results_path)

    pivot = df.pivot_table(
        index="prompt",
        values="hallucination"
    )

    plt.figure(figsize=(10, 20))
    sns.heatmap(pivot, cmap="Reds")
    plt.title("Hallucination Heatmap")
    plt.tight_layout()
    plt.savefig(f"{png_f}")
