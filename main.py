from __future__ import annotations
from dataclasses import dataclass, asdict
import json
from pathlib import Path


def read_list(prompt: str) -> list[str]:
    """
    Reads a list of features from user input until empty line.
    Normalizes by stripping and lowering.
    """
    print(prompt)
    print("Вводьте по 1 ознаці на рядок. Порожній рядок = кінець введення.\n")
    items: list[str] = []
    while True:
        s = input("> ").strip()
        if s == "":
            break
        items.append(s.lower())
    return items


def yn(prompt: str) -> bool:
    while True:
        s = input(prompt).strip().lower()
        if s in ("y", "yes", "так", "т", "1"):
            return True
        if s in ("n", "no", "ні", "н", "0"):
            return False
        print("Відповідь не зрозумів. Напишіть так/ні (y/n).")


@dataclass
class KnowledgeBase:
    obj1_name: str
    obj2_name: str
    features_1: set[str]
    features_2: set[str]
    common: set[str]

    def normalize_invariants(self) -> None:
        """Ensure no overlaps between unique lists; overlaps go to common."""
        inter = self.features_1 & self.features_2
        if inter:
            self.features_1 -= inter
            self.features_2 -= inter
            self.common |= inter

    def predict(self, observed: set[str]) -> tuple[str, dict]:
        """
        Returns predicted object name and debug stats.
        We always return a conclusion, even if uncertain.
        """
        m1 = len(observed & self.features_1)
        m2 = len(observed & self.features_2)
        mc = len(observed & self.common)

        known = observed & (self.features_1 | self.features_2 | self.common)
        unknown = observed - known

        # Decide
        if m1 > m2:
            pred = self.obj1_name
            confidence = "впевнено"
        elif m2 > m1:
            pred = self.obj2_name
            confidence = "впевнено"
        else:
            # tie or 0/0: still must decide
            # heuristic: choose the class with larger knowledge base, else obj1
            if len(self.features_2) > len(self.features_1):
                pred = self.obj2_name
            else:
                pred = self.obj1_name
            confidence = "невпевнено"

        stats = {
            "match_obj1_unique": m1,
            "match_obj2_unique": m2,
            "match_common": mc,
            "known_count": len(known),
            "unknown_count": len(unknown),
            "unknown": sorted(unknown),
            "confidence": confidence,
        }
        return pred, stats

    def learn_from_feedback(self, observed: set[str], predicted: str, is_correct: bool) -> None:
        """
        Adjust KB according to feedback to remove contradictions.
        """
        if predicted not in (self.obj1_name, self.obj2_name):
            raise ValueError("predicted must be one of object names")

        if is_correct:
            true_name = predicted
        else:
            true_name = self.obj2_name if predicted == self.obj1_name else self.obj1_name

        # Helper references
        if true_name == self.obj1_name:
            true_set = self.features_1
            other_set = self.features_2
        else:
            true_set = self.features_2
            other_set = self.features_1

        # For each observed feature, update KB
        for f in observed:
            if f in self.common:
                continue

            if f in other_set:
                # It appears in true object but was unique to the other => contradiction
                other_set.remove(f)
                self.common.add(f)
                continue

            if f in true_set:
                continue

            # New feature: add to true object's unique list
            true_set.add(f)

        # Finally ensure invariants hold
        self.normalize_invariants()

    def save(self, path: str | Path) -> None:
        data = {
            "obj1_name": self.obj1_name,
            "obj2_name": self.obj2_name,
            "features_1": sorted(self.features_1),
            "features_2": sorted(self.features_2),
            "common": sorted(self.common),
        }
        Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def load(path: str | Path) -> "KnowledgeBase":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        kb = KnowledgeBase(
            obj1_name=data["obj1_name"],
            obj2_name=data["obj2_name"],
            features_1=set(map(str.lower, data.get("features_1", []))),
            features_2=set(map(str.lower, data.get("features_2", []))),
            common=set(map(str.lower, data.get("common", []))),
        )
        kb.normalize_invariants()
        return kb


def main():
    print("=== Лабораторна №1: система розпізнавання з самонавчанням ===\n")

    use_load = yn("Завантажити базу знань з файлу kb.json? (так/ні): ")
    if use_load and Path("kb.json").exists():
        kb = KnowledgeBase.load("kb.json")
        print("✅ Базу знань завантажено.\n")
    else:
        obj1 = input("Введіть назву об'єкта 1: ").strip() or "Об'єкт 1"
        obj2 = input("Введіть назву об'єкта 2: ").strip() or "Об'єкт 2"

        f1 = set(read_list(f"Введіть ознаки, що характеризують «{obj1}»"))
        f2 = set(read_list(f"Введіть ознаки, що характеризують «{obj2}»"))

        kb = KnowledgeBase(obj1, obj2, f1, f2, set())
        kb.normalize_invariants()

        print("\n✅ Початкове навчання завершено.")
        print(f"Унікальні ознаки «{kb.obj1_name}»: {sorted(kb.features_1)}")
        print(f"Унікальні ознаки «{kb.obj2_name}»: {sorted(kb.features_2)}")
        print(f"Загальні ознаки: {sorted(kb.common)}\n")

    print("=== Режим розпізнавання (Ctrl+C щоб вийти) ===\n")

    while True:
        observed_list = read_list("Введіть ознаки невідомого об'єкта")
        observed = set(observed_list)

        if not observed:
            print("Порожній набір ознак — давайте ще раз 🙂\n")
            continue

        predicted, stats = kb.predict(observed)

        print("\n--- Результат розпізнавання ---")
        print(f"Мій висновок: це «{predicted}» ({stats['confidence']}).")
        print(
            f"Збіги: {kb.obj1_name}={stats['match_obj1_unique']}, "
            f"{kb.obj2_name}={stats['match_obj2_unique']}, "
            f"загальні={stats['match_common']}"
        )
        if stats["unknown_count"] > 0:
            print(f"Нові (ще невідомі) ознаки: {stats['unknown']}")

        correct = yn("Я вгадав(ла)? (так/ні): ")

        kb.learn_from_feedback(observed, predicted, correct)

        print("\n📚 Оновлена база знань:")
        print(f"Унікальні «{kb.obj1_name}»: {sorted(kb.features_1)}")
        print(f"Унікальні «{kb.obj2_name}»: {sorted(kb.features_2)}")
        print(f"Загальні: {sorted(kb.common)}\n")

        kb.save("kb.json")
        print("💾 Збережено у kb.json\n")


if __name__ == "__main__":
    main()
