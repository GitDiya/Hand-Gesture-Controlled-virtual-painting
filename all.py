import cv2
import mediapipe as mp
import numpy as np
import threading  # Import threading for asynchronous saving

# Initialize Mediapipe hand detection
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

# Initialize variables
brush_color = (0, 0, 255)  # Default Red color
brush_thickness = 10  # Default brush thickness
eraser_thickness = 50
canvas = None
tool = 'brush'  # Default tool
is_saving = False  # Flag to indicate saving status

# Brush size options
brush_sizes = [5, 10, 15, 20]  # Available brush sizes
current_brush_size_index = 1  # Default brush size index (10)

# Colors for toolbar and color section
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
save_btn = (370, 10, 470, 40)  # Save button position
close_btn = (490, 10, 590, 40)  # Close button position

# Brush size button positions
size_buttons = [(10 + i * 60, 50, 70 + i * 60, 90) for i in range(len(brush_sizes))]  # Size buttons

# Function to save the canvas
def save_canvas(canvas):
    global is_saving
    is_saving = True
    cv2.imwrite('canvas_image.png', canvas)  # Save the canvas as an image
    print("Canvas saved as 'canvas_image.png'")  # Notify that the canvas has been saved
    is_saving = False

# Open the webcam
cap = cv2.VideoCapture(0)

with mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.8,
        min_tracking_confidence=0.5) as hands:

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)  # Flip the frame horizontally
        h, w, c = frame.shape
        
        # Define color button positions after getting the frame dimensions
        color_buttons = {
            "Red": (w - 110, 60, w - 10, 100),
            "Green": (w - 110, 110, w - 10, 150),
            "Blue": (w - 110, 160, w - 10, 200),
            "Yellow": (w - 110, 210, w - 10, 250),
            "Black": (w - 110, 260, w - 10, 300)
        }

        # If canvas is not initialized, create a blank one
        if canvas is None:
            canvas = np.zeros((h, w, 3), dtype=np.uint8)
        
        # Convert the frame to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Extract coordinates for the tip of the index finger (landmark 8)
                index_finger_tip = hand_landmarks.landmark[8]
                ix, iy = int(index_finger_tip.x * w), int(index_finger_tip.y * h)

                # Increase sensitivity by allowing a margin around the buttons
                margin = 10  # Margin for sensitivity

                # Check if index finger is touching any toolbar button with margin
                if (brush_btn[0] - margin < ix < brush_btn[ 2] + margin) and (brush_btn[1] - margin < iy < brush_btn[3] + margin):
                    tool = 'brush'
                elif (eraser_btn[0] - margin < ix < eraser_btn[2] + margin) and (eraser_btn[1] - margin < iy < eraser_btn[3] + margin):
                    tool = 'eraser'
                elif (clear_btn[0] - margin < ix < clear_btn[2] + margin) and (clear_btn[1] - margin < iy < clear_btn[3] + margin):
                    canvas = np.zeros((h, w, 3), dtype=np.uint8)  # Clear the canvas
                elif (save_btn[0] - margin < ix < save_btn[2] + margin) and (save_btn[1] - margin < iy < save_btn[3] + margin):
                    if not is_saving:  # Check if not already saving
                        threading.Thread(target=save_canvas, args=(canvas,)).start()  # Start saving in a new thread
                elif (close_btn[0] - margin < ix < close_btn[2] + margin) and (close_btn[1] - margin < iy < close_btn[3] + margin):
                    cap.release()
                    cv2.destroyAllWindows()
                    exit()  # Check if index finger is touching any size button
                for i, (x1, y1, x2, y2) in enumerate(size_buttons):
                    if (x1 - margin < ix < x2 + margin) and (y1 - margin < iy < y2 + margin):
                        current_brush_size_index = i  # Change the current brush size index
                        brush_thickness = brush_sizes[current_brush_size_index]  # Update brush thickness

                # Check if index finger is touching any color button with margin
                for color_name, (x1, y1, x2, y2) in color_buttons.items():
                    if (x1 - margin < ix < x2 + margin) and (y1 - margin < iy < y2 + margin):
                        brush_color = colors[color_name]  # Change brush color

                # If only index finger is up, draw or erase based on the selected tool
                if index_finger_tip.y < hand_landmarks.landmark[7].y:
                    if tool == 'brush':
                        cv2.circle(canvas, (ix, iy), brush_thickness, brush_color, -1)
                    elif tool == 'eraser':
                        cv2.circle(canvas, (ix, iy), eraser_thickness, (0, 0, 0), -1)

                # Draw hand landmarks
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # Combine the frame and the canvas
        combined = cv2.addWeighted(frame, 0.5, canvas, 0.5, 0)

        # Draw the painting toolbar layout
        cv2.rectangle(combined, (0, 0), (w, 50), (50, 50, 50), -1)  # Toolbar background

        # Brush button
        brush_color_display = (255, 255, 255) if tool != 'brush' else brush_color
        cv2.rectangle(combined, (brush_btn[0], brush_btn[1]), (brush_btn[2], brush_btn[3]), brush_color_display, -1)
        cv2.putText(combined, "Brush", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        # Eraser button
        eraser_color_display = (255, 255, 255) if tool != 'eraser' else (0, 255, 0)
        cv2.rectangle(combined, (eraser_btn[0], eraser_btn[1]), (eraser_btn[2], eraser_btn[3]), eraser_color_display, -1)
        cv2.putText(combined, "Eraser", (140, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        # Clear button
        cv2.rectangle(combined, (clear_btn[0], clear_btn[1]), (clear_btn[2], clear_btn[3]), (255, 0, 0), -1)
        cv2.putText(combined, "Clear", (260, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        # Save button
        cv2.rectangle(combined, ( save_btn[0], save_btn[1]), (save_btn[2], save_btn[3]), (0, 255, 255), -1)
        cv2.putText(combined, "Save", (380, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        # Close button
        cv2.rectangle(combined, (close_btn[0], close_btn[1]), (close_btn[2], close_btn[3]), (255, 255, 0), -1)
        cv2.putText(combined, "Close", (490, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        # Draw size buttons
        for i, (x1, y1, x2, y2) in enumerate(size_buttons):
            size_color = (255, 255, 255) if i != current_brush_size_index else (0, 255, 0)
            cv2.rectangle(combined, (x1, y1), (x2, y2), size_color, -1)
            cv2.putText(combined, str(brush_sizes[i]), (x1 + 10, y1 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        # Draw color buttons in a vertical column on the right side
        for color_name, (x1, y1, x2, y2) in color_buttons.items():
            cv2.rectangle(combined, (x1, y1), (x2, y2), colors[color_name], -1)
            cv2.putText(combined, color_name, (x1 + 10, y1 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        # Display the result in full-screen mode
        cv2.namedWindow('Virtual Paint', cv2.WND_PROP_FULLSCREEN)
        cv2.setWindowProperty('Virtual Paint', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.imshow('Virtual Paint', combined)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()