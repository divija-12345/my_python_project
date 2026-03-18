from flask import Flask, render_template, Response, request, jsonify,redirect,url_for
import cv2
import mediapipe as mp
import numpy as np

app = Flask(__name__)

current_filter = "glasses"
camera_running = False
last_frame = None

# ==========================
# MEDIAPIPE SETUP
# ==========================
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# ==========================
# IMAGE LOADER (CLEAN TRANSPARENCY)
# ==========================
def load_png(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)

    if img is None:
        raise Exception(f"Image not found: {path}")

    # Ensure 4 channels
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)

    # Remove white background (strong)
    b, g, r, a = cv2.split(img)
    mask = (r > 200) & (g > 200) & (b > 200)
    img[:, :, 3] = np.where(mask, 0, a)

    # Smooth alpha edges
    img[:, :, 3] = cv2.GaussianBlur(img[:, :, 3], (5, 5), 0)

    return img

filters = {
    "glasses": load_png("static/glass.png"),
    "mask": load_png("static/mask.png"),
    "hat": load_png("static/hat.png")
}

# ==========================
# OVERLAY FUNCTION
# ==========================
def overlay(bg, overlay_img, x, y, w, h):
    overlay_img = cv2.resize(overlay_img, (w, h))

    h_bg, w_bg, _ = bg.shape
    x, y = max(0, x), max(0, y)

    if x + w > w_bg:
        w = w_bg - x
    if y + h > h_bg:
        h = h_bg - y

    overlay_img = overlay_img[0:h, 0:w]

    alpha = overlay_img[:, :, 3] / 255.0
    alpha[alpha < 0.2] = 0  # remove weak edges

    alpha = np.dstack([alpha]*3)

    roi = bg[y:y+h, x:x+w]

    bg[y:y+h, x:x+w] = (
        alpha * overlay_img[:, :, :3] +
        (1 - alpha) * roi
    ).astype(np.uint8)

    return bg

# ==========================
# VIDEO STREAM
# ==========================
def generate_frames():
    global camera_running, last_frame

    cap = cv2.VideoCapture(0,cv2.CAP_DSHOW)
    cap.set(3, 640)
    cap.set(4, 480)

    prev_x, prev_y = 0, 0

    while camera_running:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        h, w, _ = frame.shape

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                nose = face_landmarks.landmark[1]
                upper_lip = face_landmarks.landmark[13]
                lower_lip = face_landmarks.landmark[14]

                left = face_landmarks.landmark[33]
                right = face_landmarks.landmark[263]

                x1, y1 = int(left.x * w), int(left.y * h)
                x2, y2 = int(right.x * w), int(right.y * h)

                eye_distance = abs(x2 - x1)

                # ======================
                # 😎 GLASSES
                # ======================
                if current_filter == "glasses":
                    width = int(eye_distance * 2.6)
                    height = int(width * 0.65)

                    x = int((x1 + x2)/2 - width/2)
                    y = int((y1 + y2)/2 - height/2)

                    frame = overlay(frame, filters[current_filter], x, y, width, height)

                # ======================
                # 😷 MASK (MOUTH BASED)
                # ======================
                elif current_filter == "mask":
                    mx = int(nose.x * w)
                    my = int((upper_lip.y + lower_lip.y) / 2 * h)

                    width = int(eye_distance * 3.0)
                    height = int(width * 0.9)

                    x = int(mx - width / 2)
                    y = int(my - height / 2)

                    frame = overlay(frame, filters[current_filter], x, y, width, height)

                # ======================
                # 🎩 HAT
                # ======================
                elif current_filter == "hat":
                    width = int(eye_distance * 3.3)
                    height = int(width * 0.8)

                    x = int((x1 + x2)/2 - width/2)
                    y = int((y1 + y2)/2 - height/2)

                    y -= int(height * 1.7)

                    frame = overlay(frame, filters[current_filter], x, y, width, height)

        last_frame = frame.copy()

        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

        cv2.waitKey(1)

    cap.release()
    print("Camera released")

# ==========================
# ROUTES
# ==========================
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/start_camera')
def start_camera():
    global camera_running
    camera_running = True
    return "started"

@app.route('/stop_camera')
def stop_camera():
    global camera_running
    camera_running = False
    return redirect(url_for('index'))

@app.route('/set_filter', methods=['POST'])
def set_filter():
    global current_filter
    current_filter = request.json['filter']
    return jsonify({"status": "ok"})

# ==========================
# CAPTURE IMAGE
# ==========================
@app.route('/capture')
def capture():
    global last_frame

    if last_frame is not None:
        path = "static/capture.jpg"
        cv2.imwrite(path, last_frame)
        return jsonify({"image": path})

    return jsonify({"error": "No frame available"})

# ==========================
if __name__ == "__main__":
    app.run(debug=True, threaded=True)