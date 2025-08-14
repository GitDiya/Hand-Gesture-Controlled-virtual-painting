import cv2
import mediapipe as mp
import numpy as np
import threading
import time  # Import time for managing delays

# Initialize Mediapipe hand detection
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

# Initialize variables
brush_color = (0, 0, 255)  # Default Red color
brush_thickness = 10  # Default brush thicknessb
eraser_thickness = 50
canvas = None
tool = 'brush'  # Default tool
is_saving = False  # Flag to indicate saving status

# Brush size options
brush_sizes = [5, 10, 15, 20]  # Available brush sizes
current_brush_size_index = 1  # Default brush size index (10)

# Colors for the dropdown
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

# Dropdown button positions
size_dropdown = (10, 50, 110, 90)  # Brush size dropdown
color_dropdown = (130, 50, 230, 90)  # Color dropdown

# Timing variables
last_size_change_time = 0
last_color_change_time = 0
selection_delay = 0.5  # Delay in seconds for dropdown selection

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
                if (brush_btn[0] - margin < ix < brush_btn[2] + margin) and (brush_btn[1] - margin < iy < brush_btn[3] + margin):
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
                    exit()  # Check if index finger is touching the size dropdown
                if (size_dropdown[0] - margin < ix < size_dropdown[2] + margin) and (size_dropdown[1] - margin < iy < size_dropdown[3] + margin):
                    current_time = time.time()
                    if current_time - last_size_change_time > selection_delay:  # Check if enough time has passed
                        current_brush_size_index = (current_brush_size_index + 1) % len(brush_sizes)  # Cycle through brush sizes
                        brush_thickness = brush_sizes[current_brush_size_index]  # Update brush thickness
                        last_size_change_time = current_time  # Update the last change time
                # Check if index finger is touching the color dropdown
                if (color_dropdown[0] - margin < ix < color_dropdown[2] + margin) and (color_dropdown[1] - margin < iy < color_dropdown[3] + margin):
                    current_time = time.time()
                    if current_time - last_color_change_time > selection_delay:  # Check if enough time has passed
                        current_color_index = (list(colors.keys()).index(next(k for k, v in colors.items() if v == brush_color)) + 1) % len(colors)  # Cycle through colors
                        brush_color = list(colors.values())[current_color_index]  # Update brush color
                        last_color_change_time = current_time  # Update the last change time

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
        cv2.rectangle(combined, (save_btn[0], save_btn[1]), (save_btn[2], save_btn[3]), (0, 255, 255), -1)
        cv2.putText(combined, "Save", (380, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        # Close button
        cv2.rectangle(combined, (close_btn[0], close_btn[1]), (close_btn[2], close_btn[3]), (255, 255, 0), -1)
        cv2.putText(combined, "Close", (490, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        # Draw size dropdown
        cv2.rectangle(combined, (size_dropdown[0], size_dropdown[1]), (size_dropdown[2], size_dropdown[3]), (200, 200, 200), -1)
        cv2.putText(combined, f"Size: {brush_sizes[current_brush_size_index]}", (size_dropdown[0] + 10, size_dropdown[1] + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        # Draw color dropdown
        cv2.rectangle(combined, (color_dropdown[0], color_dropdown[1]), (color_dropdown[2], color_dropdown[3]), (200, 200, 200), -1)
        current_color_name = list(colors.keys())[list(colors.values()).index(brush_color)]
        cv2.putText(combined, f"Color: {current_color_name}", (color_dropdown[0] + 10, color_dropdown[1] + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        # Display the result in full-screen mode
        cv2.namedWindow('Virtual Paint', cv2.WND_PROP_FULLSCREEN)
        cv2.setWindowProperty('Virtual Paint', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.imshow('Virtual Paint', combined)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()