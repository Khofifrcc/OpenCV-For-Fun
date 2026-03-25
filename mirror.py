import cv2
import mediapipe as mp
import numpy as np
import math

# ========= LOAD GAMBAR MONYET (dari upload) =========
monkey_files = [
    "monkey_surprised.jpg",  # pose kaget
    "monkey_pointing.jpg",   # pose nunjuk
    "monkey_thinking1.jpg",  # pose mikir
    "monkey_neutral.jpg",    # pose netral
    "monkey_wink.jpg",       # pose wink
]


monkey_names = ["surprised", "pointing", "thinking", "neutral", "wink"]

monkeys = {}
W, H = 640, 480

for name, path in zip(monkey_names, monkey_files):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Gambar tidak ditemukan: {path}")
    monkeys[name] = cv2.resize(img, (W, H))

# ========= MEDIAPIPE SETUP =========
mp_face_mesh = mp.solutions.face_mesh
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# ========= HELPER =========
def lm_px(lm, w, h):
    return int(lm.x * w), int(lm.y * h)

def dist(a, b):
    return math.dist(a, b)

def mouth_open_ratio(face, w, h):
    lm = face.landmark
    top = lm_px(lm[13], w, h)
    bot = lm_px(lm[14], w, h)
    left = lm_px(lm[78], w, h)
    right = lm_px(lm[308], w, h)
    return dist(top, bot) / (dist(left, right) + 1e-6)

def eye_ratio(face, w, h, left=True):
    lm = face.landmark
    if left:
        top = lm_px(lm[159], w, h)
        bot = lm_px(lm[145], w, h)
        l = lm_px(lm[130], w, h)
        r = lm_px(lm[243], w, h)
    else:
        top = lm_px(lm[386], w, h)
        bot = lm_px(lm[374], w, h)
        l = lm_px(lm[362], w, h)
        r = lm_px(lm[263], w, h)

    return dist(top, bot) / (dist(l, r) + 1e-6)

def is_pointing(hand, w, h):
    lm = hand.landmark
    idx_up = lm[8].y * h < lm[6].y * h

    mid = lm[12].y * h < lm[10].y * h
    ring = lm[16].y * h < lm[14].y * h
    pink = lm[20].y * h < lm[18].y * h

    return idx_up and not (mid or ring or pink)

def is_thinking(face, hand, w, h):
    chin = lm_px(face.landmark[152], w, h)
    tip = lm_px(hand.landmark[8], w, h)
    return dist(chin, tip) < 0.08 * math.hypot(w, h)

# ========= WEBCAM =========
cap = cv2.VideoCapture(0)
cap.set(3, W)
cap.set(4, H)

while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    face_res = face_mesh.process(rgb)
    hand_res = hands.process(rgb)

    face = face_res.multi_face_landmarks[0] if face_res.multi_face_landmarks else None
    hand = hand_res.multi_hand_landmarks[0] if hand_res.multi_hand_landmarks else None


    # ========= DETEKSI POSE =========
    pose = "neutral"

    if face:
        mouth_open = mouth_open_ratio(face, w, h) > 0.34
        left_eye = eye_ratio(face, w, h, left=True)
        right_eye = eye_ratio(face, w, h, left=False)
        wink = (left_eye < 0.18 and right_eye > 0.22) or (right_eye < 0.18 and left_eye > 0.22)

        pointing = hand and is_pointing(hand, w, h)
        thinking = hand and is_thinking(face, hand, w, h)

        if pointing:
            pose = "pointing"
        elif thinking:
            pose = "thinking"
        elif mouth_open:
            pose = "surprised"
        elif wink:
            pose = "wink"
        else:
            pose = "neutral"

    monkey_img = monkeys[pose]

    # tampilkan pose di kiri
    cv2.putText(frame, f"Pose: {pose}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    combo = np.hstack((frame, monkey_img))
    cv2.imshow("Monkey Mirror", combo)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
