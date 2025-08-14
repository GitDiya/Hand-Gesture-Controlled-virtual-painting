import cv2
import mediapipe as mp
import numpy as np
import threading
from collections import deque

# Mediapipe setup
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

# Initial settings
brush_color = (0, 0, 255)
brush_thickness = 10
eraser_thickness = 50
canvas = None
tool = 'brush'
is_saving = False

# For smoothing
smoothing_buffer = deque(maxlen=5)
movement_threshold = 2.5  # Minimum distance to draw

# Color options
colors = {
    "Red": (0, 0, 255),
    "Green": (0, 255, 0),
    "Blue": (255, 0, 0),
    "Yellow": (0, 255, 255),
    "Black": (0, 0, 0)
}

# Toolbar button positions
brush_btn = (10, 10, 110, 40)
eraser_btn = (130, 10, 230, 40)
clear_btn = (250, 10, 350, 40)
save_btn = (370, 10, 470, 40)
close_btn = (490, 10, 590, 40)

# Save canvas
def save_canvas(canvas):
    global is_saving
    is_saving = True
    cv2.imwrite('canvas_image.png', canvas)
    print("Canvas saved as 'canvas_image.png'")
    is_saving = False

# Start webcam
cap = cv2.VideoCapture(0)

with mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.8,
        min_tracking_confidence=0.5) as hands:

    prev_x, prev_y = None, None

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, c = frame.shape

        color_buttons = {
            "Red": (w - 110, 60, w - 10, 100),
            "Green": (w - 110, 110, w - 10, 150),
            "Blue": (w - 110, 160, w - 10, 200),
            "Yellow": (w - 110, 210, w - 10, 250),
            "Black": (w - 110, 260, w - 10, 300)
        }

        if canvas is None:
            canvas = np.zeros((h, w, 3), dtype=np.uint8)

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Get fingertip coordinates
                index_tip = hand_landmarks.landmark[8]
                thumb_tip = hand_landmarks.landmark[4]
                ix, iy = int(index_tip.x * w), int(index_tip.y * h)
                tx, ty = int(thumb_tip.x * w), int(thumb_tip.y * h)

                # Detect menu button touches
                margin = 10
                if (brush_btn[0] - margin < ix < brush_btn[2] + margin) and (brush_btn[1] - margin < iy < brush_btn[3] + margin):
                    tool = 'brush'
                elif (eraser_btn[0] - margin < ix < eraser_btn[2] + margin) and (eraser_btn[1] - margin < iy < eraser_btn[3] + margin):
                    tool = 'eraser'
                elif (clear_btn[0] - margin < ix < clear_btn[2] + margin) and (clear_btn[1] - margin < iy < clear_btn[3] + margin):
                    canvas = np.zeros((h, w, 3), dtype=np.uint8)
                elif (save_btn[0] - margin < ix < save_btn[2] + margin) and (save_btn[1] - margin < iy < save_btn[3] + margin):
                    if not is_saving:
                        threading.Thread(target=save_canvas, args=(canvas.copy(),)).start()
                elif (close_btn[0] - margin < ix < close_btn[2] + margin) and (close_btn[1] - margin < iy < close_btn[3] + margin):
                    cap.release()
                    cv2.destroyAllWindows()
                    exit()

                # Color selection
                for color_name, (x1, y1, x2, y2) in color_buttons.items():
                    if (x1 - margin < ix < x2 + margin) and (y1 - margin < iy < y2 + margin):
                        brush_color = colors[color_name]

                # Pinch detection between index and thumb
                distance = np.hypot(tx - ix, ty - iy)
                draw_threshold = 40

                if distance < draw_threshold:
                    smoothing_buffer.append((ix, iy))

                    # Only draw if movement is significant
                    if len(smoothing_buffer) >= 2:
                        avg_x = int(np.mean([pt[0] for pt in smoothing_buffer]))
                        avg_y = int(np.mean([pt[1] for pt in smoothing_buffer]))

                        if prev_x is None:
                            prev_x, prev_y = avg_x, avg_y

                        move_dist = np.hypot(prev_x - avg_x, prev_y - avg_y)

                        if move_dist > movement_threshold:
                            if tool == 'brush':
                                cv2.line(canvas, (prev_x, prev_y), (avg_x, avg_y), brush_color, brush_thickness)
                            elif tool == 'eraser':
                                cv2.line(canvas, (prev_x, prev_y), (avg_x, avg_y), (0, 0, 0), eraser_thickness)

                            prev_x, prev_y = avg_x, avg_y
                else:
                    smoothing_buffer.clear()
                    prev_x, prev_y = None, None

                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # Blend canvas with frame
        combined = cv2.addWeighted(frame, 0.5, canvas, 0.5, 0)

        # Toolbar
        cv2.rectangle(combined, (0, 0), (w, 50), (50, 50, 50), -1)

        cv2.rectangle(combined, brush_btn[:2], brush_btn[2:], (255, 255, 255) if tool != 'brush' else brush_color, -1)
        cv2.putText(combined, "Brush", (brush_btn[0]+10, brush_btn[3]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        cv2.rectangle(combined, eraser_btn[:2], eraser_btn[2:], (255, 255, 255) if tool != 'eraser' else (0, 255, 0), -1)
        cv2.putText(combined, "Eraser", (eraser_btn[0]+10, eraser_btn[3]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        cv2.rectangle(combined, clear_btn[:2], clear_btn[2:], (255, 0, 0), -1)
        cv2.putText(combined, "Clear", (clear_btn[0]+10, clear_btn[3]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        cv2.rectangle(combined, save_btn[:2], save_btn[2:], (0, 255, 255), -1)
        cv2.putText(combined, "Save", (save_btn[0]+10, save_btn[3]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        cv2.rectangle(combined, close_btn[:2], close_btn[2:], (255, 255, 0), -1)
        cv2.putText(combined, "Close", (close_btn[0]+10, close_btn[3]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        for color_name, (x1, y1, x2, y2) in color_buttons.items():
            cv2.rectangle(combined, (x1, y1), (x2, y2), colors[color_name], -1)
            cv2.putText(combined, color_name, (x1 + 5, y1 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)

        # Show final output
        cv2.namedWindow('Virtual Paint', cv2.WND_PROP_FULLSCREEN)
        cv2.setWindowProperty('Virtual Paint', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.imshow('Virtual Paint', combined)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
