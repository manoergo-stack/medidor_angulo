import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import datetime

# Función para calcular ángulo entre 3 puntos
def calcular_angulo(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angulo = np.abs(radians * 180.0 / np.pi)
    return 360 - angulo if angulo > 180 else angulo

# Inicializar MediaPipe Pose
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

# Abrir cámara y definir grabación
cap = cv2.VideoCapture(0)
fecha = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
video_out = cv2.VideoWriter(f'registro_{fecha}.avi', cv2.VideoWriter_fourcc(*'XVID'), 20, (640, 480))

# DataFrame para almacenar ángulos
columnas = [
    "Ang_Codo_Izq", "Ang_Codo_Der", "Ang_Hombro_Izq", "Ang_Hombro_Der",
    "Ang_Rodilla_Izq", "Ang_Rodilla_Der", "Ang_Cadera_Izq", "Ang_Cadera_Der",
    "Ang_Tobillo_Izq", "Ang_Tobillo_Der", "Ang_Tronco", "Frame"
]
registro = []

with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (640, 480))
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(image_rgb)

        if results.pose_landmarks:
            lm = results.pose_landmarks.landmark
            h, w, _ = frame.shape
            def pto(p): return [int(lm[p].x * w), int(lm[p].y * h)]

            # Puntos clave
            hombro_I = pto(mp_pose.PoseLandmark.LEFT_SHOULDER)
            codo_I = pto(mp_pose.PoseLandmark.LEFT_ELBOW)
            muñeca_I = pto(mp_pose.PoseLandmark.LEFT_WRIST)

            hombro_D = pto(mp_pose.PoseLandmark.RIGHT_SHOULDER)
            codo_D = pto(mp_pose.PoseLandmark.RIGHT_ELBOW)
            muñeca_D = pto(mp_pose.PoseLandmark.RIGHT_WRIST)

            cadera_I = pto(mp_pose.PoseLandmark.LEFT_HIP)
            rodilla_I = pto(mp_pose.PoseLandmark.LEFT_KNEE)
            tobillo_I = pto(mp_pose.PoseLandmark.LEFT_ANKLE)

            cadera_D = pto(mp_pose.PoseLandmark.RIGHT_HIP)
            rodilla_D = pto(mp_pose.PoseLandmark.RIGHT_KNEE)
            tobillo_D = pto(mp_pose.PoseLandmark.RIGHT_ANKLE)

            columna = pto(mp_pose.PoseLandmark.NOSE)  # Referencia para tronco
            centro_cadera = [(cadera_I[0]+cadera_D[0])//2, (cadera_I[1]+cadera_D[1])//2]

            # Cálculo de ángulos
            ang_codo_I = calcular_angulo(hombro_I, codo_I, muñeca_I)
            ang_codo_D = calcular_angulo(hombro_D, codo_D, muñeca_D)
            ang_hombro_I = calcular_angulo(codo_I, hombro_I, cadera_I)
            ang_hombro_D = calcular_angulo(codo_D, hombro_D, cadera_D)
            ang_rodilla_I = calcular_angulo(cadera_I, rodilla_I, tobillo_I)
            ang_rodilla_D = calcular_angulo(cadera_D, rodilla_D, tobillo_D)
            ang_cadera_I = calcular_angulo(hombro_I, cadera_I, rodilla_I)
            ang_cadera_D = calcular_angulo(hombro_D, cadera_D, rodilla_D)
            ang_tobillo_I = calcular_angulo(rodilla_I, tobillo_I, [tobillo_I[0], tobillo_I[1] + 50])
            ang_tobillo_D = calcular_angulo(rodilla_D, tobillo_D, [tobillo_D[0], tobillo_D[1] + 50])
            ang_tronco = calcular_angulo(columna, centro_cadera, [centro_cadera[0], centro_cadera[1] + 100])

            # Mostrar ángulos en pantalla
            for ang, pt in zip(
                [ang_codo_I, ang_codo_D, ang_hombro_I, ang_hombro_D, ang_rodilla_I, ang_rodilla_D,
                 ang_cadera_I, ang_cadera_D, ang_tobillo_I, ang_tobillo_D, ang_tronco],
                [codo_I, codo_D, hombro_I, hombro_D, rodilla_I, rodilla_D,
                 cadera_I, cadera_D, tobillo_I, tobillo_D, centro_cadera]):
                cv2.putText(frame, str(int(ang)), tuple(pt), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            # Guardar ángulos en registro
            registro.append([
                ang_codo_I, ang_codo_D, ang_hombro_I, ang_hombro_D,
                ang_rodilla_I, ang_rodilla_D, ang_cadera_I, ang_cadera_D,
                ang_tobillo_I, ang_tobillo_D, ang_tronco, frame_count
            ])

        frame_count += 1
        video_out.write(frame)
        cv2.imshow("Postura y Ángulos en Tiempo Real", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# Guardar resultados
df = pd.DataFrame(registro, columns=columnas)
df.to_excel(f"angulos_registro_{fecha}.xlsx", index=False)

cap.release()
video_out.release()
cv2.destroyAllWindows()

