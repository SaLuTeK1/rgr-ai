from pathlib import Path
import math
import json

import gensim.downloader as api


# =========================
# НАЛАШТУВАННЯ ШЛЯХІВ
# =========================
PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_CACHE_DIR = PROJECT_ROOT / "models_cache"

RESULTS_DIR.mkdir(exist_ok=True)
MODELS_CACHE_DIR.mkdir(exist_ok=True)


# =========================
# ДОПОМІЖНІ ФУНКЦІЇ
# =========================
def cosine_similarity(vec1, vec2) -> float:
    """
    Обчислення косинусної подібності між двома векторами.
    """
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    norm1 = math.sqrt(sum(a * a for a in vec1))
    norm2 = math.sqrt(sum(b * b for b in vec2))

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return dot_product / (norm1 * norm2)


def load_model():
    """
    Завантаження попередньо натренованої моделі GloVe.
    """
    print("Завантаження моделі glove-wiki-gigaword-50...")
    print("Перший запуск може зайняти трохи часу, бо модель буде завантажена з інтернету.\n")

    # Модель кешується автоматично gensim'ом у системному кеші.
    # Для лабораторної цього достатньо.
    model = api.load("glove-wiki-gigaword-50")

    print("Модель успішно завантажена.")
    print(f"Розмір словника моделі: {len(model.index_to_key)} слів\n")
    return model


def find_similar_words(model, query_word: str, top_n: int = 10):
    """
    Знаходження найближчих слів до заданого.
    Додатково вручну перевіряємо косинусну подібність.
    """
    query_word = query_word.strip().lower()

    if query_word not in model.key_to_index:
        return None

    query_vector = model[query_word]
    most_similar = model.most_similar(query_word, topn=top_n)

    results = []
    for similar_word, model_score in most_similar:
        similar_vector = model[similar_word]
        manual_cosine = cosine_similarity(query_vector, similar_vector)

        results.append({
            "word": similar_word,
            "model_similarity": float(model_score),
            "manual_cosine_similarity": float(manual_cosine)
        })

    return results


def save_results_to_txt(query_word: str, results: list):
    output_path = RESULTS_DIR / f"similar_words_{query_word}.txt"

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("Лабораторна №5\n")
        f.write("Варіант 1\n")
        f.write("Знаходження семантично близьких слів\n\n")
        f.write(f"Введене слово: {query_word}\n\n")
        f.write("Найближчі слова:\n")

        for idx, item in enumerate(results, start=1):
            f.write(
                f"{idx}. {item['word']} | "
                f"similarity (model) = {item['model_similarity']:.6f} | "
                f"cosine_similarity = {item['manual_cosine_similarity']:.6f}\n"
            )

    return output_path


def save_results_to_json(query_word: str, results: list):
    output_path = RESULTS_DIR / f"similar_words_{query_word}.json"

    data = {
        "lab": "Lab-5",
        "variant": 1,
        "task": "Semantic similar words search",
        "query_word": query_word,
        "results": results
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)

    return output_path


def print_results(query_word: str, results: list):
    print(f"\nСемантично близькі слова до '{query_word}':\n")
    for idx, item in enumerate(results, start=1):
        print(
            f"{idx}. {item['word']:<15} | "
            f"similarity (model): {item['model_similarity']:.6f} | "
            f"cosine_similarity: {item['manual_cosine_similarity']:.6f}"
        )
    print()


# =========================
# ОСНОВНА ЛОГІКА
# =========================
def main():
    print("=== Лабораторна №5 ===")
    print("Варіант №1")
    print("Пошук семантично близьких слів за допомогою GloVe\n")

    model = load_model()

    while True:
        query_word = input(
            "Введіть англійське слово "
            "(наприклад: king, queen, music, computer) "
            "або 'exit' для виходу: "
        ).strip().lower()

        if query_word == "exit":
            print("Завершення роботи програми.")
            break

        if not query_word:
            print("Ви не ввели слово. Спробуйте ще раз.\n")
            continue

        results = find_similar_words(model, query_word, top_n=10)

        if results is None:
            print(f"Слово '{query_word}' відсутнє у словнику моделі.\n")
            continue

        print_results(query_word, results)

        txt_path = save_results_to_txt(query_word, results)
        json_path = save_results_to_json(query_word, results)

        print(f"Результати збережено у файли:")
        print(f"- {txt_path}")
        print(f"- {json_path}\n")


if __name__ == "__main__":
    main()