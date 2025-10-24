import cv2
import mediapipe as mp
import time
import numpy as np


class FaceMeshDetector:
    def __init__(self,
                 static_mode=False,
                 max_faces=2,
                 min_detection_confidence=0.5,
                 min_tracking_confidence=0.5,
                 smooth_factor=0.5):

        # Inicialización de MediaPipe
        self.mpDraw = mp.solutions.drawing_utils
        self.mpFaceMesh = mp.solutions.face_mesh
        self.faceMesh = self.mpFaceMesh.FaceMesh(
            static_image_mode=static_mode,
            max_num_faces=max_faces,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )

        self.drawSpec = self.mpDraw.DrawingSpec(color=(0, 255, 0),
                                                thickness=1,
                                                circle_radius=1)

        # Factor de suavizado
        self.smooth_factor = smooth_factor
        self.previous_faces = []  # Guarda los puntos previos

    def findFaceMesh(self, img, draw=True):
        """
        Detecta malla facial con suavizado de movimiento.
        """
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.faceMesh.process(imgRGB)
        faces = []

        if self.results.multi_face_landmarks:
            for face_idx, faceLms in enumerate(self.results.multi_face_landmarks):
                ih, iw, ic = img.shape
                face = []
                for lm in faceLms.landmark:
                    x, y = int(lm.x * iw), int(lm.y * ih)
                    face.append((x, y))

                # Suavizar respecto al frame anterior
                if len(self.previous_faces) > face_idx:
                    prev_face = self.previous_faces[face_idx]
                    if len(prev_face) == len(face):
                        face = [
                            (
                                int(self.smooth_factor * fx + (1 - self.smooth_factor) * px),
                                int(self.smooth_factor * fy + (1 - self.smooth_factor) * py)
                            )
                            for (fx, fy), (px, py) in zip(face, prev_face)
                        ]

                if draw:
                    for (x, y) in face[::10]:  # dibuja cada 10 puntos (más limpio)
                        cv2.circle(img, (x, y), 2, (0, 255, 0), -1)

                faces.append(face)

        # Guardar para el próximo frame
        self.previous_faces = faces

        return img, faces


def main():
    cap = cv2.VideoCapture(0)
    pTime = 0
    detector = FaceMeshDetector(max_faces=2, smooth_factor=0.5)

    while True:
        success, img = cap.read()
        if not success:
            break

        img, faces = detector.findFaceMesh(img)

        if faces:
            cv2.putText(img, f'Rostros: {len(faces)}', (20, 50),
                        cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 255), 2)

        # FPS
        cTime = time.time()
        fps = 1 / (cTime - pTime)
        pTime = cTime
        cv2.putText(img, f'FPS: {int(fps)}', (20, 90),
                    cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)

        cv2.imshow("Face Mesh (Suavizado)", img)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
