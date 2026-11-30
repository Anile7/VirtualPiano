
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import accuracy_score, classification_report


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

predictions = model.predict(X_test)

print("\nРЕЗУЛЬТАТЫ ОЦЕНКИ")

for i, finger in enumerate(FINGER_NAMES):
    accuracy = accuracy_score(
        y_test.iloc[:, i],
        predictions[:, i]
    )

    print(f"\n{finger}: точность {accuracy * 100:.2f}%")

    print(
        classification_report(
            y_test.iloc[:, i],
            predictions[:, i],
            zero_division=0
        )
    )

exact_accuracy = accuracy_score(y_test, predictions)

print(
    f"\nОбщая точность всех пяти пальцев одновременно: "
    f"{exact_accuracy * 100:.2f}%"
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
