import cv2
import mediapipe as mp
import math

# Fonction utilitaire pour calculer distance
def distance(p1, p2):
    return math.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)

# Initialisation MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

with mp_hands.Hands(
    max_num_hands=2,  # ✅ maintenant 2 mains
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) as hands:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w, _ = frame.shape
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        if results.multi_hand_landmarks:
            for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                # Dessin des landmarks
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                # Détection main ouverte / fermée
                index_tip = hand_landmarks.landmark[8]
                wrist = hand_landmarks.landmark[0]
                dist = distance(index_tip, wrist)

                # Déterminer position horizontale de la main
                x_center = int(index_tip.x * w)

                if dist < 0.2:  # si poing fermé
                    state = "Poing ferme"
                else:
                    state = "Main ouverte"

                # Déterminer gauche ou droite
                if x_center < w // 3:
                    direction = "Tournez a gauche"
                elif x_center > (2 * w) // 3:
                    direction = "Tournez a droite"
                else:
                    direction = "Centre"

                # Affichage du texte
                cv2.putText(frame, f"Main {idx+1}: {state}", (10, 50 + idx*60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0) if state=="Main ouverte" else (0, 0, 255), 2)

                cv2.putText(frame, direction, (10, 80 + idx*60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

        cv2.imshow("Hand Tracking", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
