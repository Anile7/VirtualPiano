
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score

# -------------------- Настройки --------------------

DATA_FILE = Path(__file__).with_name("hand_data.csv")
MODEL_FILE = Path(__file__).with_name("finger_model.pkl")

FINGER_NAMES = ["Thumb", "Index", "Middle", "Ring", "Pinky"]

# -------------------- Загрузка данных --------------------

print("Загрузка обучающих данных...")

data = pd.read_csv(DATA_FILE)

# Удаляем строки с отсутствующими значениями
data = data.dropna()

X = data.iloc[:, :42]
y = data[FINGER_NAMES].astype(int)

print(f"Количество примеров: {len(data)}")
print(f"Количество признаков: {X.shape[1]}")

# Проверяем наличие обоих классов для каждого пальца
for finger in FINGER_NAMES:
    print(f"\n{finger}:")
    print(y[finger].value_counts().sort_index())

    if y[finger].nunique() < 2:
        raise ValueError(
            f"Для пальца {finger} недостаточно примеров: "
            "нужны и поднятые, и опущенные состояния."
        )

# -------------------- Разделение данных --------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nДанные разделены:")
print(f"Обучающая выборка: {len(X_train)}")
print(f"Тестовая выборка: {len(X_test)}")

# -------------------- Создание модели --------------------

base_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

model = MultiOutputClassifier(base_model)

# -------------------- Обучение --------------------

print("\nНачинаем обучение модели...")

model.fit(X_train, y_train)

print("Обучение завершено!")

# -------------------- Оценка модели --------------------

# Предсказания на обучающей и тестовой выборках
train_predictions = model.predict(X_train)
test_predictions = model.predict(X_test)

print("\nРЕЗУЛЬТАТЫ ОЦЕНКИ")

train_accuracies = []
test_accuracies = []
train_f1_scores = []
test_f1_scores = []

for i, finger in enumerate(FINGER_NAMES):

    # Метрики на обучающей выборке
    train_accuracy = accuracy_score(
        y_train.iloc[:, i],
        train_predictions[:, i]
    )

    train_f1 = f1_score(
        y_train.iloc[:, i],
        train_predictions[:, i],
        average="macro",
        zero_division=0
    )

    # Метрики на тестовой выборке
    test_accuracy = accuracy_score(
        y_test.iloc[:, i],
        test_predictions[:, i]
    )

    test_f1 = f1_score(
        y_test.iloc[:, i],
        test_predictions[:, i],
        average="macro",
        zero_division=0
    )

    train_accuracies.append(train_accuracy)
    test_accuracies.append(test_accuracy)
    train_f1_scores.append(train_f1)
    test_f1_scores.append(test_f1)

    print(f"\n{finger}:")
    print(f"Обучающая Accuracy: {train_accuracy * 100:.2f}%")
    print(f"Тестовая Accuracy: {test_accuracy * 100:.2f}%")
    print(f"Обучающая Macro F1: {train_f1:.4f}")
    print(f"Тестовая Macro F1: {test_f1:.4f}")

    print("\nОтчёт по тестовой выборке:")
    print(
        classification_report(
            y_test.iloc[:, i],
            test_predictions[:, i],
            zero_division=0
        )
    )

# Средние показатели по пяти пальцам
print("\nСРЕДНИЕ ПОКАЗАТЕЛИ")

print(
    f"Обучающая Accuracy: "
    f"{sum(train_accuracies) / len(train_accuracies) * 100:.2f}%"
)

print(
    f"Тестовая Accuracy: "
    f"{sum(test_accuracies) / len(test_accuracies) * 100:.2f}%"
)

print(
    f"Обучающая Macro F1: "
    f"{sum(train_f1_scores) / len(train_f1_scores):.4f}"
)

print(
    f"Тестовая Macro F1: "
    f"{sum(test_f1_scores) / len(test_f1_scores):.4f}"
)

# Точность одновременного распознавания всех пяти пальцев
train_exact_accuracy = accuracy_score(y_train, train_predictions)
test_exact_accuracy = accuracy_score(y_test, test_predictions)

print(
    f"\nОбщая точность всех пяти пальцев одновременно "
    f"(обучающая выборка): {train_exact_accuracy * 100:.2f}%"
)

print(
    f"Общая точность всех пяти пальцев одновременно "
    f"(тестовая выборка): {test_exact_accuracy * 100:.2f}%"
)

# -------------------- Сохранение модели --------------------

joblib.dump(
    {
        "model": model,
        "feature_names": list(X.columns),
        "finger_names": FINGER_NAMES
    },
    MODEL_FILE
)

print(f"\nМодель сохранена: {MODEL_FILE.name}")
