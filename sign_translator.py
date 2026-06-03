from collections import deque, Counter
import cv2
import numpy as np
import mediapipe as mp
from PIL import Image, ImageDraw, ImageFont

# ==================================================
# CONFIG
# ==================================================

TAMIL_FONT_PATH = "NotoSansTamil-Regular.ttf"
TAMIL_FONT_SIZE = 48

STABLE_FRAMES = 6
CAMERA_INDEX = 0

VOCAB = {
    "open_palm": ("Hello", "வணக்கம்"),
    "fist": ("Yes", "ஆம்"),
    "thumbs_up": ("Good", "நல்லது"),
    "peace": ("Peace", "அமைதி"),
    "point": ("You", "நீங்கள்"),
    "three": ("Thank you", "நன்றி"),
    "iloveyou": ("I Love You", "நான் உன்னை நேசிக்கிறேன்"),
}

# ==================================================
# FONT LOADING
# ==================================================

try:
    tamil_font = ImageFont.truetype(
        TAMIL_FONT_PATH,
        TAMIL_FONT_SIZE
    )
    HAS_TAMIL = True

except (OSError, IOError):
    tamil_font = None
    HAS_TAMIL = False

    print(
        f"[WARNING] Tamil font not found at "
        f"{TAMIL_FONT_PATH}. Showing English only."
    )


def draw_tamil(frame_bgr, text, position,
               color_rgb=(0, 255, 180)):

    if not HAS_TAMIL or not text:
        return frame_bgr

    img = Image.fromarray(
        cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    )

    draw = ImageDraw.Draw(img)

    draw.text(
        position,
        text,
        font=tamil_font,
        fill=color_rgb
    )

    return cv2.cvtColor(
        np.array(img),
        cv2.COLOR_RGB2BGR
    )


# ==================================================
# GESTURE DETECTION
# ==================================================

TIPS = {
    "index": 8,
    "middle": 12,
    "ring": 16,
    "pinky": 20
}

PIPS = {
    "index": 6,
    "middle": 10,
    "ring": 14,
    "pinky": 18
}


def finger_states(landmarks, hand_label):

    states = []

    # Thumb detection
    if hand_label == "Right":
        states.append(
            landmarks[4].x < landmarks[3].x
        )
    else:
        states.append(
            landmarks[4].x > landmarks[3].x
        )

    # Other fingers
    for finger in ["index", "middle", "ring", "pinky"]:
        states.append(
            landmarks[TIPS[finger]].y <
            landmarks[PIPS[finger]].y
        )

    return states


def classify(states):

    thumb, index, middle, ring, pinky = states

    if not any(states):
        return "fist"

    if all(states):
        return "open_palm"

    if thumb and not index and not middle and not ring and not pinky:
        return "thumbs_up"

    if not thumb and index and middle and not ring and not pinky:
        return "peace"

    if not thumb and index and not middle and not ring and not pinky:
        return "point"

    if not thumb and index and middle and ring and not pinky:
        return "three"

    if thumb and index and not middle and not ring and pinky:
        return "iloveyou"

    return None


# ==================================================
# MAIN PROGRAM
# ==================================================

def main():

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print("Could not open webcam.")
        return

    history = deque(maxlen=STABLE_FRAMES)
    confirmed = None

    with mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6
    ) as hands:

        while True:

            success, frame = cap.read()

            if not success:
                break

            frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            results = hands.process(rgb)

            current = None

            if results.multi_hand_landmarks:

                hand_lms = results.multi_hand_landmarks[0]

                label = (
                    results.multi_handedness[0]
                    .classification[0]
                    .label
                )

                mp_draw.draw_landmarks(
                    frame,
                    hand_lms,
                    mp_hands.HAND_CONNECTIONS
                )

                states = finger_states(
                    hand_lms.landmark,
                    label
                )

                current = classify(states)

            history.append(current)

            if len(history) == STABLE_FRAMES:

                most_common, count = (
                    Counter(history)
                    .most_common(1)[0]
                )

                if (
                    most_common is not None and
                    count >= STABLE_FRAMES - 1
                ):
                    confirmed = most_common

            h, w = frame.shape[:2]

            cv2.rectangle(
                frame,
                (0, 0),
                (w, 110),
                (30, 30, 30),
                -1
            )

            if confirmed and confirmed in VOCAB:

                english, tamil = VOCAB[confirmed]

                cv2.putText(
                    frame,
                    english,
                    (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 180),
                    2
                )

                frame = draw_tamil(
                    frame,
                    tamil,
                    (20, 55)
                )

            else:

                cv2.putText(
                    frame,
                    "Show a gesture...",
                    (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (180, 180, 180),
                    2
                )

            cv2.putText(
                frame,
                "Press Q to quit",
                (20, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (200, 200, 200),
                1
            )

            cv2.imshow(
                "Sign -> English + Tamil",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main() 