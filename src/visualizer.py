import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

def plot_jump_statistics(stats_list):
    # Извлекаем данные
    overlaps = [s['token_overlap'] for s in stats_list]
    similarities = [s['logit_cosine'] for s in stats_list]
    distances = [s['edit_dist_normalized'] for s in stats_list]
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    sns.set_style("whitegrid")

    # 1. Процент совпадения токенов
    sns.histplot(overlaps, bins=15, kde=True, ax=axes[0], color='skyblue')
    axes[0].set_title('Token Agreement (Projected vs Final)')
    axes[0].set_xlabel('% of matching tokens')
    axes[0].set_ylabel('Count of Prompts')

    # 2. Косинусное сходство логитов
    sns.boxplot(y=similarities, ax=axes[1], color='lightgreen')
    axes[1].set_title('Logit Vector Cosine Similarity')
    axes[1].set_ylabel('Similarity (0 to 1)')

    # 3. Нормализованное расстояние Левенштейна (чем меньше, тем лучше)
    sns.barplot(x=list(range(len(distances))), y=distances, ax=axes[2], color='salmon')
    axes[2].set_title('Normalized Edit Distance')
    axes[2].set_xlabel('Prompt ID')
    axes[2].set_ylabel('Distance (lower is better)')

    plt.tight_layout()
    plt.savefig('jump_analysis.png')
    print("График сохранен как jump_analysis.png")
    plt.show()