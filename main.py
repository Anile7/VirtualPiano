import cv2
import mediapipe as mp
import time
import numpy as np
import sounddevice as sd
import fluidsynth
import threading
from pathlib import Path
import joblib

# -------------------- Настройки --------------------

CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720


# -------------------- MediaPipe --------------------

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=0,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6
)

# -------------------- ML-модель --------------------

MODEL_PATH = Path(__file__).with_name("finger_model.pkl")

saved_model = joblib.load(MODEL_PATH)

model = saved_model["model"]
FINGER_NAMES = saved_model["finger_names"]

# Оптимизация скорости предсказания
for estimator in model.estimators_:
    estimator.n_jobs = 1

print("ML-модель успешно загружена!")

import math


# -------------------- Finger Detection with ML --------------------

def detect_fingers(hand_landmarks):
    landmarks = hand_landmarks.landmark

    wrist_x = landmarks[0].x
    wrist_y = landmarks[0].y

    palm_size = math.hypot(
        landmarks[5].x - landmarks[17].x,
        landmarks[5].y - landmarks[17].y
    )

    features = []

    for landmark in landmarks:
        x = (landmark.x - wrist_x) / palm_size
        y = (landmark.y - wrist_y) / palm_size

        features.extend([x, y])

    prediction = model.predict([features])[0]

    finger_states = {
        finger: bool(state)
        for finger, state in zip(FINGER_NAMES, prediction)
    }

    return finger_states


# -------------------- Virtual Piano --------------------

FINGER_NOTES = {
    "Thumb": 0,
    "Index": 1,
    "Middle": 2,
    "Ring": 3,
    "Pinky": 4
}


def draw_keyboard(frame, finger_states):
    h, w, _ = frame.shape

    white_count = 14
    keyboard_height = 200
    keyboard_top = h - keyboard_height

    key_width = w / white_count

    # Последовательность нот белых клавиш
    note_names = [
        "C", "D", "E", "F", "G", "A", "B",
        "C", "D", "E", "F", "G", "A", "B"
    ]

    # Определяем активные клавиши
    active_keys = set()

    for finger, key_index in FINGER_NOTES.items():
        if finger_states.get(finger, False):
            active_keys.add(key_index)

    # Отрисовка белых клавиш
    for i in range(white_count):

        x1 = int(i * key_width)
        x2 = int((i + 1) * key_width)

        color = (160, 220, 255) if i in active_keys else (245, 245, 245)

        cv2.rectangle(
            frame,
            (x1, keyboard_top),
            (x2, h),
            color,
            -1
        )

        cv2.rectangle(
            frame,
            (x1, keyboard_top),
            (x2, h),
            (0, 0, 0),
            2
        )

        octave = 4 + (i // 7)

        cv2.putText(
            frame,
            f"{note_names[i]}{octave}",
            (x1 + 8, h - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 0),
            1
        )

    # Отрисовка черных клавиш
    black_positions = [0, 1, 3, 4, 5, 7, 8, 10, 11, 12]

    black_width = int(key_width * 0.6)
    black_height = int(keyboard_height * 0.6)

    for position in black_positions:

        x_center = int((position + 1) * key_width)

        x1 = x_center - black_width // 2
        x2 = x_center + black_width // 2

        cv2.rectangle(
            frame,
            (x1, keyboard_top),
            (x2, keyboard_top + black_height),
            (20, 20, 20),
            -1
        )

        cv2.rectangle(
            frame,
            (x1, keyboard_top),
            (x2, keyboard_top + black_height),
            (0, 0, 0),
            2
        )

# -------------------- Audio Engine --------------------


class PianoSynth:
    def __init__(self):
        self.sample_rate = 44100
        self.active_notes = set()
        self.lock = threading.Lock()

        # Создаём звуковой движок
        self.synth = fluidsynth.Synth(samplerate=self.sample_rate)

        # Загружаем SoundFont
        soundfont_path = Path(__file__).with_name("FluidR3_GM.sf2")

        if not soundfont_path.exists():
            raise FileNotFoundError(
                f"Не найден файл SoundFont: {soundfont_path}"
            )

        self.soundfont_id = self.synth.sfload(str(soundfont_path))

        if self.soundfont_id == -1:
            raise RuntimeError("Не удалось загрузить SoundFont")

        # Выбираем инструмент: Acoustic Grand Piano
        self.synth.program_select(0, self.soundfont_id, 0, 0)

        # Запускаем аудиопоток
        self.stream = sd.OutputStream(
            samplerate=self.sample_rate,
            channels=2,
            dtype="float32",
            blocksize=1024,
            callback=self.audio_callback
        )

        self.stream.start()

    def set_notes(self, notes):
        notes = set(notes)

        with self.lock:
            # Включаем новые ноты
            for note in notes - self.active_notes:
                self.synth.noteon(0, note, 100)

            # Выключаем отпущенные ноты
            for note in self.active_notes - notes:
                self.synth.noteoff(0, note)

            self.active_notes = notes

    def audio_callback(self, outdata, frames, time_info, status):
        with self.lock:
            samples = self.synth.get_samples(frames)

        audio = samples.reshape(-1, 2).astype(np.float32) / 32768.0
        outdata[:] = audio

    def close(self):
        with self.lock:
            for note in self.active_notes:
                self.synth.noteoff(0, note)

            self.active_notes.clear()

        self.stream.stop()
        self.stream.close()
        self.synth.delete()


# -------------------- Audio --------------------

piano = PianoSynth()

FINGER_MIDI = {
    "Thumb": 60,    # C4
    "Index": 62,    # D4
    "Middle": 64,   # E4
    "Ring": 65,     # F4
    "Pinky": 67     # G4
}

# -------------------- Камера --------------------

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

if not cap.isOpened():
    print("Ошибка: не удалось открыть камеру.")
    hands.close()
    raise SystemExit


print("VirtualPiano запущен!")
print("Нажмите Q для выхода.")


# -------------------- Основной цикл --------------------

previous_time = 0

# Измерение времени обработки до отправки команды звуку
latency_samples = []
previous_notes = set()

try:
    while True:
        success, frame = cap.read()

        if not success:
            print("Ошибка получения изображения с камеры.")
            break

        frame_start = time.perf_counter()
        # Зеркальное отображение
        frame = cv2.flip(frame, 1)

        # Уменьшение изображения для ускорения MediaPipe
        small_frame = cv2.resize(
            frame,
            (640, 360),
            interpolation=cv2.INTER_LINEAR
        )

        # Преобразование изображения для MediaPipe
        rgb_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        # Распознавание руки
        results = hands.process(rgb_frame)

        active_fingers = {}
        playing_notes = set()

        # Если рука найдена
        if results.multi_hand_landmarks:

            for hand_landmarks in results.multi_hand_landmarks:

                # Отображение 21 точки и соединяющих их линий
                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                # Получение координат точек
                h, w, _ = frame.shape

                # Определение положения пальцев
                finger_states = detect_fingers(hand_landmarks)

                active_fingers = finger_states

                playing_notes = {
                    FINGER_MIDI[finger]
                    for finger, is_raised in finger_states.items()
                    if is_raised
                }

                # Отображение состояний пальцев
                y_position = 150

                for finger, is_raised in finger_states.items():
                    status = "UP" if is_raised else "DOWN"

                    color = (0, 255, 0) if is_raised else (0, 0, 255)

                    cv2.putText(
                        frame,
                        f"{finger}: {status}",
                        (30, y_position),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        color,
                        2
                    )

                    y_position += 35


                for landmark in hand_landmarks.landmark:
                    x = int(landmark.x * w)
                    y = int(landmark.y * h)

                    # Дополнительное отображение точек
                    cv2.circle(
                        frame,
                        (x, y),
                        4,
                        (0, 255, 0),
                        -1
                    )

                cv2.putText(
                    frame,
                    "Hand detected",
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

        else:
            
            cv2.putText(
                frame,
                "Show your hand",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )

        # Измерение времени обработки до отправки команды звуку
        if playing_notes != previous_notes:

            # Учитываем только появление новых нот
            if playing_notes - previous_notes:

                command_start = time.perf_counter()

                piano.set_notes(playing_notes)

                command_end = time.perf_counter()

                latency_ms = (command_end - frame_start) * 1000
                latency_samples.append(latency_ms)

                print(f"Время обработки до команды звуку: {latency_ms:.2f} мс")

            else:
                piano.set_notes(playing_notes)

            previous_notes = playing_notes.copy()

        else:
            piano.set_notes(playing_notes)

        draw_keyboard(frame, active_fingers)

        # Расчёт FPS
        current_time = time.time()

        if previous_time != 0:
            fps = 1 / (current_time - previous_time)

            cv2.putText(
                frame,
                f"FPS: {int(fps)}",
                (30, 130),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0),
                2
            )

        previous_time = current_time

        # Отображение окна
        cv2.imshow("VirtualPiano - Hand Tracking", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break



finally:
    if latency_samples:
        print("\n--- Результаты измерения времени обработки ---")
        print(f"Количество измерений: {len(latency_samples)}")
        print(f"Минимальное время: {min(latency_samples):.2f} мс")
        print(f"Среднее время: {np.mean(latency_samples):.2f} мс")
        print(f"Медианное время: {np.median(latency_samples):.2f} мс")
        print(f"Максимальное время: {max(latency_samples):.2f} мс")
    cap.release()
    hands.close()
    piano.close()
    cv2.destroyAllWindows()

    print("VirtualPiano завершил работу.")
