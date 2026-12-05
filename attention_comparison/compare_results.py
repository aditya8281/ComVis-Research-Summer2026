#!/usr/bin/env python3
"""
Compare results across different attention modules (SE, CBAM, ECA, MHA) and baselines.
Generates comparison tables and visualizations.
"""

import json
import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def load_metrics(model_dir):
    """Load metrics.json from a model directory."""
    metrics_path = os.path.join(model_dir, "results_1", "metrics.json")
    if not os.path.exists(metrics_path):
        return None
    with open(metrics_path) as f:
        return json.load(f)

def load_all_results(base_dir="."):
    """Load all results from attention_comparison and other directories."""
    results = []
    
    # Baseline models (80/20, 4 runs)
    baseline_dirs = [
        "densenet169_Mendeley", "resnet50_Mendeley", "densenet201_Mendeley",
        "efficientnetv2s_Mendeley", "mobilenetv2_Mendeley", "vgg16_Mendeley",
        "densenet169_PlantVillage", "resnet50_PlantVillage", "densenet201_PlantVillage",
        "densenet169_Mendeley(only final layer)"
    ]
    
    for dir_name in baseline_dirs:
        dir_path = os.path.join(base_dir, dir_name)
        if not os.path.exists(dir_path):
            continue
        for run_idx in range(4):
            metrics_path = os.path.join(dir_path, f"results_{run_idx+1}", "metrics.json")
            if os.path.exists(metrics_path):
                with open(metrics_path) as f:
                    metrics = json.load(f)
                metrics["model"] = dir_name
                metrics["type"] = "baseline"
                metrics["run"] = run_idx + 1
                results.append(metrics)
    
    # MHA models
    mha_dirs = [
        "densenet169_Mendeley_mha", "resnet50_Mendeley_mha", "densenet201_Mendeley_mha",
        "efficientnetv2s_Mendeley_mha", "mobilenetv2_Mendeley_mha", "vgg16_Mendeley_mha",
        "densenet169_Mendeley_mha", "resnet50_Mendeley_mha", "densenet201_Mendeley_mha",
        "efficientnetv2s_Mendeley_mha", "mobilenetv2_Mendeley_mha", "vgg16_Mendeley_mha"
    ]
    
    for dir_name in mha_dirs:
        dir_path = os.path.join(base_dir, dir_name)
        if not os.path.exists(dir_path):
            continue
        for run_idx in range(4):
            metrics_path = os.path.join(dir_path, f"results_{run_idx+1}", "metrics.json")
            if os.path.exists(metrics_path):
                with open(metrics_path) as f:
                    metrics = json.load(f)
                metrics["model"] = dir_name.replace("_Mendeley_mha", "")
                metrics["type"] = "mha"
                metrics["attention"] = "MHA"
                metrics["run"] = run_idx + 1
                results.append(metrics)
    
    # SE, CBAM, ECA comparison models
    attention_dirs = [
        "densenet169_Mendeley_se", "resnet50_Mendeley_se", "densenet201_Mendeley_se",
        "efficientnetv2s_Mendeley_se", "mobilenetv2_Mendeley_se", "vgg16_Mendeley_se",
        "densenet169_Mendeley_cbam", "resnet50_Mendeley_cbam", "densenet201_Mendeley_cbam",
        "efficientnetv2s_Mendeley_cbam", "mobilenetv2_Mendeley_cbam", "vgg16_Mendeley_cbam",
        "densenet169_Mendeley_eca", "resnet50_Mendeley_eca", "densenet201_Mendeley_eca",
        "efficientnetv2s_Mendeley_eca", "mobilenetv2_Mendeley_eca", "vgg16_Mendeley_eca"
    ]
    
    for dir_name in attention_dirs:
        dir_path = os.path.join("attention_comparison", dir_name)
        if not os.path.exists(dir_path):
            continue
        for run_idx in range(4):
            metrics_path = os.path.join(dir_path, f"results_{run_idx+1}", "metrics.json")
            if os.path.exists(metrics_path):
                with open(metrics_path) as f:
                    metrics = json.load(f)
                # Extract attention type from dir name
                if "_se" in dir_name:
                    attention = "SE"
                elif "_cbam" in dir_name:
                    attention = "CBAM"
                elif "_eca" in dir_name:
                    attention = "ECA"
                else:
                    attention = "Unknown"
                
                model_name = dir_name.replace("_Mendeley_se", "").replace("_Mendeley_cbam", "").replace("_Mendeley_eca", "")
                metrics["model"] = model_name
                metrics["type"] = "attention"
                metrics["attention"] = attention
                metrics["run"] = run_idx + 1
                results.append(metrics)
    
    return pd.DataFrame(results)

def generate_comparison_table(df):
    """Generate comparison tables."""
    if df.empty:
        print("No results found!")
        return
    
    # Average across runs for each model+type combination
    df["accuracy_pct"] = df["accuracy"] * 100
    df["balanced_accuracy_pct"] = df["balanced_accuracy"] * 100
    df["precision_pct"] = df["precision"] * 100
    df["recall_pct"] = df["recall"] * 100
    df["f1_pct"] = df["f1_score"] * 100
    
    # Mendeley results only
    mendeley_df = df[df["model"].str.contains("Mendeley") | df["model"].isin([
        "densenet169", "resnet50", "densenet201", "efficientnetv2s", "mobilenetv2", "vgg16"
    ])]
    
    # Group by model and attention type
    summary = mendeley_df.groupby(["model", "attention"]).agg({
        "accuracy_pct": ["mean", "std"],
        "balanced_accuracy_pct": ["mean", "std"],
        "f1_pct": ["mean", "std"],
        "mcc": ["mean", "std"]
    }).round(2)
    
    summary.columns = ["_".join(col).strip() for col in summary.columns.values]
    summary = summary.reset_index()
    
    return summary

def generate_latex_table(df):
    """Generate LaTeX table for paper."""
    if df.empty:
        return ""
    
    latex = df.to_latex(index=False, float_format="%.2f")
    return latex

def plot_comparison(df, output_dir="attention_comparison/results"):
    """Generate comparison plots."""
    os.makedirs(output_dir, exist_ok=True)
    
    if df.empty:
        return
    
    # Filter Mendeley only
    mendeley_df = df[df["model"].isin(["densenet169", "resnet50", "densenet201", 
                                        "efficientnetv2s", "mobilenetv2", "vgg16"])]
    mendeley_df["accuracy_pct"] = mendeley_df["accuracy"] * 100
    mendeley_df["balanced_accuracy_pct"] = mendeley_df["balanced_accuracy"] * 100
    
    # Group by model and attention
    plot_df = mendeley_df.groupby(["model", "attention"]).agg({
        "accuracy": "mean",
        "balanced_accuracy": "mean",
        "f1_score": "mean"
    }).reset_index()
    plot_df["accuracy_pct"] = plot_df["accuracy"] * 100
    plot_df["balanced_accuracy_pct"] = plot_df["balanced_accuracy"] * 100
    
    # Plot 1: Accuracy comparison
    plt.figure(figsize=(14, 8))
    models = ["densenet169", "resnet50", "densenet201", "efficientnetv2s", "mobilenetv2", "vgg16"]
    attentions = ["baseline", "SE", "CBAM", "ECA", "MHA"]
    
    x = range(len(models))
    width = 0.15
    
    for i, attn in enumerate(attentions):
        values = []
        for model in models:
            row = plot_df[(plot_df["model"] == model) & (plot_df["attention"] == attn)]
            if len(row) > 0:
                values.append(row["accuracy"].values[0] * 100)
            else:
                values.append(0)
        plt.bar([x + i * width for x in range(len(models))], values, width, label=attn)
    
    plt.xlabel("Model")
    plt.ylabel("Accuracy (%)")
    plt.title("Accuracy Comparison: Baseline vs Attention Modules (Mendeley)")
    plt.xticks([x + 2 * width for x in range(len(models))], models, rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.savefig("attention_comparison/results/accuracy_comparison.png", dpi=300)
    plt.close()
    
    # Plot 2: Balanced Accuracy
    plt.figure(figsize=(14, 8))
    for i, attn in enumerate(attentions):
        values = []
        for model in models:
            row = plot_df[(plot_df["model"] == model) & (plot_df["attention"] == attn)]
            if len(row) > 0:
                values.append(row["balanced_accuracy"].values[0] * 100)
            else:
                values.append(0)
        plt.bar([x + i * width for x in range(len(models))], values, width, label=attn)
    
    plt.xlabel("Model")
    plt.ylabel("Balanced Accuracy (%)")
    plt.title("Balanced Accuracy Comparison: Baseline vs Attention Modules (Mendeley)")
    plt.xticks([x + 2 * 0.15 for x in range(len(models))], models, rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.savefig("attention_comparison/results/balanced_accuracy_comparison.png", dpi=300)
    plt.close()
    
    # Plot 3: MHA vs Baseline improvement
    plt.figure(figsize=(10, 6))
    baseline = plot_df[plot_df["attention"] == "baseline"].set_index("model")["accuracy"]
    mha = plot_df[plot_df["attention"] == "MHA"].set_index("model")["accuracy"]
    improvement = (mha - baseline) * 100
    
    models_with_mha = improvement.dropna().index.tolist()
    values = improvement.dropna().values * 100
    
    plt.bar(range(len(models_with_mha)), values)
    plt.xlabel("Model")
    plt.ylabel("Improvement (%)")
    plt.title("MHA Improvement over Baseline (Mendeley)")
    plt.xticks(range(len(models_with_mha)), models_with_mha, rotation=45)
    plt.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    plt.tight_layout()
    plt.savefig("attention_comparison/results/mha_improvement.png", dpi=300)
    plt.close()
    
    print(f"Plots saved to {output_dir}")

def main():
    print("Loading results...")
    df = load_all_results(".")
    
    if df.empty:
        print("No results found! Run experiments first.")
        return
    
    print(f"Loaded {len(df)} result entries")
    
    # Generate summary table
    summary = generate_comparison_table(df)
    if summary is not None:
        print("\n=== Summary Table ===")
        print(summary.to_string(index=False))
        
        # Save to CSV
        os.makedirs("attention_comparison/results", exist_ok=True)
        summary.to_csv("attention_comparison/results/comparison_summary.csv", index=False)
        print("\nSaved summary to attention_comparison/results/comparison_summary.csv")
        
        # Generate LaTeX
        latex = generate_latex_table(summary)
        with open("attention_comparison/results/comparison_table.tex", "w") as f:
            f.write(latex)
        print("Saved LaTeX table to attention_comparison/results/comparison_table.tex")
    
    # Generate plots
    plot_comparison(df)
    
    print("\nDone!")

if __name__ == "__main__":
    main()