
import cv2
import mediapipe as mp
import csv
import math
from pathlib import Path

# -------------------- Настройки --------------------

CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720

DATA_FILE = Path(__file__).with_name("hand_data.csv")

FINGER_NAMES = ["Thumb", "Index", "Middle", "Ring", "Pinky"]

# -------------------- MediaPipe --------------------

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6
)


# -------------------- Подготовка признаков --------------------

def extract_features(hand_landmarks):
    landmarks = hand_landmarks.landmark

    # Используем запястье как начало координат
    wrist_x = landmarks[0].x
    wrist_y = landmarks[0].y

    # Определяем масштаб ладони
    palm_size = math.hypot(
        landmarks[5].x - landmarks[17].x,
        landmarks[5].y - landmarks[17].y
    )

    features = []

    for landmark in landmarks:
        x = (landmark.x - wrist_x) / palm_size
        y = (landmark.y - wrist_y) / palm_size

        features.extend([x, y])

    return features


# -------------------- Создание CSV --------------------

file_exists = DATA_FILE.exists()

file = open(DATA_FILE, "a", newline="", encoding="utf-8")
writer = csv.writer(file)

if not file_exists or DATA_FILE.stat().st_size == 0:
    header = []

    for i in range(21):
        header.extend([f"x{i}", f"y{i}"])

    header.extend(FINGER_NAMES)
    writer.writerow(header)


# -------------------- Запуск камеры --------------------

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

if not cap.isOpened():
    print("Не удалось открыть камеру.")
    file.close()
    hands.close()
    raise SystemExit

print("Сбор данных запущен.")
print("Клавиши 1-5: переключить состояние пальца в метке.")
print("Пробел: сохранить пример.")
print("R: сбросить метку.")
print("Q: завершить сбор данных.")

# Начальная метка: все пальцы опущены
finger_labels = [0, 0, 0, 0, 0]

try:
    while True:
        success, frame = cap.read()

        if not success:
            print("Не удалось получить изображение.")
            break

        frame = cv2.flip(frame, 1)

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        current_features = None

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            current_features = extract_features(hand_landmarks)

        # Отображение текущей метки
        y = 35

        for i, name in enumerate(FINGER_NAMES):
            status = "UP" if finger_labels[i] else "DOWN"

            cv2.putText(
                frame,
                f"{i + 1} - {name}: {status}",
                (20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2
            )

            y += 30

        cv2.putText(
            frame,
            "SPACE - SAVE | R - RESET | Q - QUIT",
            (20, 210),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.imshow("Virtual Piano - Data Collection", frame)

        key = cv2.waitKey(1) & 0xFF

        # Переключение метки пальца
        if key in [ord("1"), ord("2"), ord("3"), ord("4"), ord("5")]:
            index = int(chr(key)) - 1
            finger_labels[index] = 1 - finger_labels[index]

        # Сброс метки
        elif key == ord("r"):
            finger_labels = [0, 0, 0, 0, 0]

        # Сохранение примера
        elif key == ord(" ") and current_features is not None:
            writer.writerow(current_features + finger_labels)
            file.flush()

            print("Пример сохранён:", finger_labels)

        # Выход
        elif key == ord("q"):
            break

finally:
    file.close()
    cap.release()
    hands.close()
    cv2.destroyAllWindows()

print("Сбор данных завершён.")
