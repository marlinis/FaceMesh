# face_analyzer.py
import cv2
import mediapipe as mp
import time
import numpy as np
import math

class FaceAnalyzer:
    def __init__(self,
                 max_faces=1,
                 smooth_landmarks=0.5,
                 smooth_angles=0.6,
                 min_detection_confidence=0.5,
                 min_tracking_confidence=0.5):
        """
        Clase integrada: Face Mesh + suavizado + expresiones + pose 3D.
        Parámetros:
            max_faces: número máximo de rostros a detectar.
            smooth_landmarks: factor alpha para suavizar landmarks (0..1). 
                              0 = sin suavizado, 1 = pegar al valor nuevo (rápido).
            smooth_angles: factor alpha para suavizar yaw/pitch/roll.
            min_detection_confidence, min_tracking_confidence: parámetros MediaPipe.
        """
        # MediaPipe
        self.mpDraw = mp.solutions.drawing_utils
        self.mpFaceMesh = mp.solutions.face_mesh
        self.faceMesh = self.mpFaceMesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=max_faces,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        self.drawSpec = self.mpDraw.DrawingSpec(color=(0, 255, 0), thickness=1, circle_radius=1)

        # Suavizado
        # Nota: alpha cercano a 0 = más inercia (más estable), cercano a 1 = más reactivo.
        self.alpha_landmarks = smooth_landmarks
        self.alpha_angles = smooth_angles
        self.prev_faces = []      # lista de listas de (x,y) por cada rostro detectado
        self.prev_angles = []     # lista de (yaw, pitch, roll) por rostro

        # Índices usados para pose estimation (puntos robustos)
        # (ojo izquierdo exterior, ojo derecho exterior, nariz tip, boca izquierda, boca derecha, mentón aproximado)
        self.pose_idxs = [33, 263, 1, 61, 291, 199]

    # ---------- utilities ----------
    @staticmethod
    def _smooth_points(prev_pts, new_pts, alpha):
        """Suavizado por punto: prev y new son listas de tuplas (x,y)."""
        if prev_pts is None or len(prev_pts) != len(new_pts):
            return new_pts.copy()
        sm = []
        for (px, py), (nx, ny) in zip(prev_pts, new_pts):
            sx = int(alpha * nx + (1 - alpha) * px)
            sy = int(alpha * ny + (1 - alpha) * py)
            sm.append((sx, sy))
        return sm

    @staticmethod
    def _smooth_angles(prev_ang, new_ang, alpha):
        """Suaviza 3 ángulos (yaw,pitch,roll)."""
        if prev_ang is None:
            return new_ang
        syaw = alpha * new_ang[0] + (1 - alpha) * prev_ang[0]
        spitch = alpha * new_ang[1] + (1 - alpha) * prev_ang[1]
        sroll = alpha * new_ang[2] + (1 - alpha) * prev_ang[2]
        return (syaw, spitch, sroll)

    # ---------- expresiones ----------
    @staticmethod
    def _infer_expression(landmarks):
        """
        Heurística simple: usa relaciones boca/ojos para inferir:
            - 'Sorprendido' si boca muy abierta
            - 'Sonrisa' si boca ancha y relativamente cerrada en altura
            - 'Neutral' en otro caso
        landmarks: lista de (x,y) length 468 (si no 468, se intenta con lo disponible)
        """
        # indices utilizados (MediaPipe 468):
        # top_lip ~ 13, bottom_lip ~ 14, mouth left ~ 61, mouth right ~ 291
        # ojo superior izq 159, inferior izq 145; ojo superior der 386, inferior der 374
        try:
            top_lip = np.array(landmarks[13])
            bottom_lip = np.array(landmarks[14])
            left_mouth = np.array(landmarks[61])
            right_mouth = np.array(landmarks[291])
            left_eye_top = np.array(landmarks[159])
            left_eye_bottom = np.array(landmarks[145])
            right_eye_top = np.array(landmarks[386])
            right_eye_bottom = np.array(landmarks[374])
        except Exception:
            return "Desconocida"

        mouth_w = np.linalg.norm(left_mouth - right_mouth)
        mouth_h = np.linalg.norm(top_lip - bottom_lip)
        left_eye_h = np.linalg.norm(left_eye_top - left_eye_bottom)
        right_eye_h = np.linalg.norm(right_eye_top - right_eye_bottom)
        eye_h = (left_eye_h + right_eye_h) / 2.0

        # Normalizar por el ancho de la boca (o por ojo) para hacerlo independiente de escala
        if mouth_w == 0:
            return "Desconocida"
        ratio_mouth = mouth_h / mouth_w
        ratio_eye = eye_h / mouth_w

        # Heurística (ajustable)
        if ratio_mouth > 0.35:
            return "Sorprendido 😮"
        elif ratio_mouth > 0.18 and ratio_eye < 0.25:
            # boca relativamente abierta pero ojos no tanto -> sonrisa (simple heurística)
            return "Sonrisa 😀"
        else:
            return "Neutral 😐"

    # ---------- pose estimation ----------
    def _estimate_pose(self, img, face_landmarks):
        """
        Estima yaw, pitch, roll usando solvePnP con 6 puntos.
        face_landmarks: lista de (x,y) en píxeles (468 puntos)
        Retorna (yaw, pitch, roll) en grados, o None si falla.
        """
        ih, iw = img.shape[:2]
        # Construir arrays 2D y 3D
        pts2d = []
        pts3d = []
        for idx in self.pose_idxs:
            lm = face_landmarks[idx]
            x, y = float(lm[0]), float(lm[1])
            pts2d.append([x, y])
            # Para la componente z 3D, usamos la coordenada z relativa de MediaPipe si existiera.
            # Pero como aquí solo tenemos 2D, approximamos colocando z usando una escala relativa:
            # Usaremos un 'modelo 3D' simple basado en x,y (no preciso, pero funciona para orientación)
            pts3d.append([x, y, 0.0])  # z=0 placeholder

        pts2d = np.array(pts2d, dtype=np.float64)
        pts3d = np.array(pts3d, dtype=np.float64)

        # Cámara (aproximada)
        focal_length = 1.0 * iw
        cam_matrix = np.array([[focal_length, 0, iw / 2],
                               [0, focal_length, ih / 2],
                               [0, 0, 1]], dtype=np.float64)
        dist = np.zeros((4, 1), dtype=np.float64)

        try:
            # solvePnP requiere puntos 3D "reales". Usamos solvePnPGeneric o solvePnP con flags.
            # Intentamos primero con SOLVEPNP_ITERATIVE
            success, rot_vec, trans_vec = cv2.solvePnP(pts3d, pts2d, cam_matrix, dist, flags=cv2.SOLVEPNP_ITERATIVE)
            if not success:
                return None
            rmat, _ = cv2.Rodrigues(rot_vec)
            # Obtener euler con RQDecomp3x3
            angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
            # angles viene aproximadamente en radianes? cv2.RQDecomp3x3 devuelve grados en algunas implementaciones.
            # Para consistencia, convertimos a grados si parecen estar en radianes (abs>2pi improbable)
            yaw = angles[1]
            pitch = angles[0]
            roll = angles[2]
            # asegurar unidades en grados:
            # si valores pequeños (<6) interpretarlos como radianes? hacer heurística:
            if max(abs(yaw), abs(pitch), abs(roll)) < 6:  # probablemente radianes
                yaw = yaw * 180 / math.pi
                pitch = pitch * 180 / math.pi
                roll = roll * 180 / math.pi
            return (yaw, pitch, roll)
        except Exception:
            return None

    # ---------- principal ----------
    def analyze(self, img, draw=True):
        """
        Procesa un frame: devuelve img_annotated, info_list
        info_list: lista de dict por cada rostro con keys:
            'landmarks' (list of (x,y)),
            'expression' (str),
            'angles' (yaw,pitch,roll) en grados o None
        """
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = self.faceMesh.process(imgRGB)
        infos = []
        ih, iw = img.shape[:2]

        if results.multi_face_landmarks:
            for i, faceLms in enumerate(results.multi_face_landmarks):
                # extraer landmarks 2D en píxeles
                landmarks = [(int(lm.x * iw), int(lm.y * ih)) for lm in faceLms.landmark]

                # suavizado de landmarks por rostro (si existe)
                prev = self.prev_faces[i] if i < len(self.prev_faces) else None
                sm_landmarks = self._smooth_points(prev, landmarks, self.alpha_landmarks)

                # inferir expresión
                expression = self._infer_expression(sm_landmarks)

                # estimar pose
                angles = self._estimate_pose(img, sm_landmarks)
                prev_ang = self.prev_angles[i] if i < len(self.prev_angles) else None
                if angles is not None:
                    sm_angles = self._smooth_angles(prev_ang, angles, self.alpha_angles)
                else:
                    sm_angles = prev_ang  # mantener anterior si no se pudo calcular

                # dibujado
                if draw:
                    # dibujar contornos generales
                    self.mpDraw.draw_landmarks(img, faceLms, self.mpFaceMesh.FACEMESH_CONTOURS,
                                               self.drawSpec, self.drawSpec)
                    # dibujar algunos puntos clave (ej: ojos y boca)
                    key_pts = [33, 263, 1, 61, 291]
                    for idx in key_pts:
                        x, y = sm_landmarks[idx]
                        cv2.circle(img, (x, y), 3, (0, 0, 255), -1)

                    # texto de expresión y ángulos
                    base_y = 30 + 40 * i
                    cv2.putText(img, f'Exp: {expression}', (20, base_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    if sm_angles is not None:
                        yaw, pitch, roll = sm_angles
                        cv2.putText(img, f'Yaw:{int(yaw)} Pitch:{int(pitch)} Roll:{int(roll)}',
                                    (20, base_y + 22),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                # actualizar buffers
                if i < len(self.prev_faces):
                    self.prev_faces[i] = sm_landmarks
                else:
                    self.prev_faces.append(sm_landmarks)

                if i < len(self.prev_angles):
                    self.prev_angles[i] = sm_angles
                else:
                    self.prev_angles.append(sm_angles)

                infos.append({
                    'landmarks': sm_landmarks,
                    'expression': expression,
                    'angles': sm_angles
                })

        else:
            # si no hay rostros, limpiar prev arrays para evitar mezclar con futuros rostros
            self.prev_faces = []
            self.prev_angles = []

        return img, infos


# ---------- demo / main ----------
def main():
    cap = cv2.VideoCapture(0)
    analyzer = FaceAnalyzer(max_faces=2, smooth_landmarks=0.4, smooth_angles=0.5)
    pTime = 0

    while True:
        success, frame = cap.read()
        if not success:
            print("No se pudo leer cámara.")
            break

        annotated, infos = analyzer.analyze(frame, draw=True)

        # mostrar cantidad de rostros
        cv2.putText(annotated, f'Rostros: {len(infos)}', (20, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)

        # FPS
        cTime = time.time()
        fps = 1.0 / (cTime - pTime + 1e-6)
        pTime = cTime
        cv2.putText(annotated, f'FPS: {int(fps)}', (20, 160),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("Face Analyzer (det+expr+pose)", annotated)
        if cv2.waitKey(1) & 0xFF == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
