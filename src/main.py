import cv2
import mediapipe as mp
import time
import os

mp_Hands = mp.solutions.hands
hands = mp_Hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
draw_utils = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)

last_save_time = 0
cooldown_seconds = 2 

while True:
    success, frame = cap.read()
    if not success:
        break
    
    finger_counter = 0
    frameRGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(frameRGB)

    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:
            landmarks = hand.landmark
            
            index_up = landmarks[8].y < landmarks[6].y
            middle_up = landmarks[12].y < landmarks[10].y
            
            ring_down = landmarks[16].y > landmarks[14].y
            pinky_down = landmarks[20].y > landmarks[18].y
            
            thumb_down = landmarks[4].x < landmarks[3].x

            if index_up and middle_up and ring_down and pinky_down:
                finger_counter = 2
                
                current_time = time.time()
                if current_time - last_save_time > cooldown_seconds:
                    if not os.path.exists('./src/images'):
                        os.makedirs('./src/images')
                    
                    file_name = f'./src/images/victory_{int(current_time)}.png'
                    cv2.imwrite(file_name, frame)
                    print(f"Screenshot saved: {file_name}")
                    last_save_time = current_time
            
            draw_utils.draw_landmarks(frame, hand, mp_Hands.HAND_CONNECTIONS)

    msg = "VICTORY DETECTED" if finger_counter == 2 else "WAITING..."
    cv2.putText(frame, msg, (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    cv2.imshow('VICTORY CAPTURE', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): 
        break

cap.release()
cv2.destroyAllWindows()