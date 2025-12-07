import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits

from art1_digits import ART1  # твій клас


digits = load_digits()
X = digits.images
y = digits.target
X_binary = (X > 7).astype(int)


def similarity_matrix(vigilance=0.7, n_samples=200):
    """
    Будує матрицю схожості (digit x category):
    [цифра 0..9] x [категорія ART1] = кількість зразків у цьому кластері.
    """
    art_net = ART1(n_input=64, vigilance=vigilance)

    # спочатку "навчаємося" на перших n_samples
    labels = []
    cats = []

    for i in range(n_samples):
        cat = art_net.predict(X_binary[i])
        cats.append(cat)
        labels.append(y[i])

    n_categories = art_net.n_categories
    sim_matrix = np.zeros((10, n_categories), dtype=int)

    for lbl, cat in zip(labels, cats):
        if 0 <= lbl <= 9 and cat >= 0:
            sim_matrix[lbl, cat] += 1

    print(f"\nМатриця схожості для ρ = {vigilance}, n_samples = {n_samples}:")
    print(sim_matrix)

    # Візуалізація як heatmap
    plt.figure(figsize=(min(12, 1 + n_categories * 0.4), 6))
    plt.imshow(sim_matrix, cmap="Blues", aspect="auto")
    plt.colorbar(label="Кількість зразків")

    plt.xlabel("Категорія ART1")
    plt.ylabel("Справжня цифра")
    plt.title(f"Матриця схожості (ρ = {vigilance}, n_samples = {n_samples})")

    plt.yticks(ticks=range(10), labels=[str(d) for d in range(10)])
    plt.xticks(ticks=range(n_categories), labels=[str(c) for c in range(n_categories)], rotation=90)

    plt.tight_layout()
    plt.show()

    return sim_matrix


if __name__ == "__main__":
    # experiment_vigilance()
    # experiment_noise(vigilance=0.7)

    # тепер матриця схожості:
    similarity_matrix(vigilance=0.7, n_samples=200)
