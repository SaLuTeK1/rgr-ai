import numpy as np
from sklearn.datasets import load_digits


class ART1:
    def __init__(self, n_input, vigilance=0.7):
        """
        n_input  – кількість вхідних нейронів (для 8x8 = 64)
        vigilance – параметр пильності ρ
        """
        self.n_input = n_input
        self.vigilance = vigilance

        self.weights_bottom_up = None   # матриця bottom-up ваг
        self.weights_top_down = None    # матриця top-down ваг
        self.n_categories = 0           # кількість створених категорій
        self.suppressed_neurons = []    # список придушених нейронів F2

    def initialize_weights(self):
        """
        Початкова ініціалізація ваг згідно ідеї ART-1.
        Створюємо одну початкову категорію з однаковими вагами.
        """
        beta = 1.0 / (1.0 + self.n_input)

        # один нейрон категорії, всі ваги рівні beta / 1
        self.weights_bottom_up = np.ones((1, self.n_input), dtype=float) * beta
        self.weights_top_down = np.ones((1, self.n_input), dtype=float)

        self.n_categories = 1
        self.suppressed_neurons = []

    def learn(self, input_pattern):
        """
        Основний алгоритм ART-1 для одного вхідного патерну.
        Повертає індекс категорії, до якої віднесено цей патерн.
        """
        if self.weights_bottom_up is None or self.weights_top_down is None:
            self.initialize_weights()

        # Розплющуємо зображення 8x8 у вектор довжини 64
        x = input_pattern.flatten().astype(int)

        if np.sum(x) == 0:
            # Порожній/нульовий вхід – сенсу класифікувати немає
            return -1

        while True:
            # Крок 1: обчислення виходів нейронів шару F2
            # T_j = sum_j (w_ij * x_i)
            T = np.sum(self.weights_bottom_up * x, axis=1)

            # Нейрони, які ще не придушені
            active_neurons = [i for i in range(len(T)) if i not in self.suppressed_neurons]

            if not active_neurons:
                # Нема активних нейронів – створюємо нову категорію
                self.create_new_category(x)
                return self.n_categories - 1

            # Крок 2: вибір переможця (winner-take-all)
            winner_idx = max(active_neurons, key=lambda i: T[i])

            # Крок 3: перевірка умови резонансу
            top_down_pattern = self.weights_top_down[winner_idx]
            intersection = np.sum(x * top_down_pattern)
            norm_input = np.sum(x)

            if norm_input == 0:
                return -1

            resonance_ratio = intersection / norm_input

            if resonance_ratio >= self.vigilance:
                # Резонанс – оновлюємо ваги переможця
                self.update_weights(winner_idx, x, intersection)
                return winner_idx
            else:
                # Нема резонансу – придушуємо цього нейрона і шукаємо інший
                self.suppressed_neurons.append(winner_idx)

    def create_new_category(self, input_pattern):
        """
        Створення нового нейрона-категорії.
        """
        x = input_pattern.astype(float)
        beta = 1.0 / (1.0 + self.n_input)

        intersection = np.sum(x)
        denom = 0.5 + intersection
        if denom == 0:
            denom = 1.0

        new_bottom_up = (x * beta) / denom
        new_top_down = x.copy()

        if self.weights_bottom_up is None or self.weights_top_down is None:
            self.weights_bottom_up = new_bottom_up.reshape(1, -1)
            self.weights_top_down = new_top_down.reshape(1, -1)
        else:
            self.weights_bottom_up = np.vstack([self.weights_bottom_up, new_bottom_up])
            self.weights_top_down = np.vstack([self.weights_top_down, new_top_down])

        self.n_categories += 1
        self.suppressed_neurons = []

    def update_weights(self, category_idx, input_pattern, intersection):
        """
        Оновлення ваг top-down та bottom-up для вже існуючої категорії.
        """
        x = input_pattern.astype(float)

        # Top-down: перетин поточного прототипу з новим патерном
        self.weights_top_down[category_idx] = x * self.weights_top_down[category_idx]

        denom = 0.5 + intersection
        if denom == 0:
            denom = 1.0

        self.weights_bottom_up[category_idx] = (
            x * self.weights_bottom_up[category_idx]
        ) / denom

    def predict(self, input_pattern):
        """
        Обгортка над learn(): очищає suppressed_neurons і повертає категорію.
        """
        self.suppressed_neurons = []
        return self.learn(input_pattern)


# Невеличкий тест, щоб переконатися, що все працює
if __name__ == "__main__":
    digits = load_digits()
    X = digits.images           # (n_samples, 8, 8)
    y = digits.target           # справжні цифри

    # Бінаризація, як у методичці
    X_binary = (X > 7).astype(int)

    art = ART1(n_input=64, vigilance=0.7)

    print("Перші 10 зразків:")
    for i in range(10):
        category = art.predict(X_binary[i])
        print(f"Зразок {i}: цифра = {y[i]}, категорія ART1 = {category}")
