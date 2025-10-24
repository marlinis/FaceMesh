"""
Detección de malla facial (Face Mesh) con MediaPipe y OpenCV.

- Clase FaceMeshDetector reutilizable.
- Demo por webcam con FPS y conteo de rostros.

Requisitos: mediapipe, opencv-python, numpy.
"""

from typing import List, Tuple

import cv2
import mediapipe as mp
import time


class FaceMeshDetector:
    def __init__(self,
                 static_mode: bool = False,
                 max_faces: int = 2,
                 min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5) -> None:

        # Inicializa MediaPipe
        self.mpDraw = mp.solutions.drawing_utils
        self.mpFaceMesh = mp.solutions.face_mesh

        self.faceMesh = self.mpFaceMesh.FaceMesh(
            static_image_mode=static_mode,
            max_num_faces=max_faces,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )

        # Especificaciones del dibujo
        self.drawSpec = self.mpDraw.DrawingSpec(color=(0, 255, 0),
                                                thickness=1,
                                                circle_radius=1)

    def close(self) -> None:
        """Libera los recursos del grafo de MediaPipe si aplica."""
        try:
            if hasattr(self.faceMesh, "close"):
                self.faceMesh.close()
        except Exception:
            # Ignorar si la versión no soporta close()
            pass

    def findFaceMesh(self, img, draw: bool = True) -> Tuple["cv2.Mat", List[List[Tuple[int, int]]]]:
        """
        Detecta la malla facial y retorna la imagen procesada y los puntos detectados.

        Args:
            img: imagen BGR de entrada (frame de OpenCV).
            draw: si True, dibuja los landmarks en la imagen.

        Returns:
            (img, faces): imagen (posiblemente anotada) y una lista de rostros;
            cada rostro es una lista de puntos (x, y) en pixeles de imagen.
        """
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.faceMesh.process(imgRGB)
        faces = []

        if self.results.multi_face_landmarks:
            for faceLms in self.results.multi_face_landmarks:
                if draw:
                    self.mpDraw.draw_landmarks(
                        img,
                        faceLms,
                        self.mpFaceMesh.FACEMESH_CONTOURS,
                        self.drawSpec,
                        self.drawSpec
                    )

                # Extraer coordenadas (x, y)
                face = []
                ih, iw, _ = img.shape
                for lm in faceLms.landmark:
                    x, y = int(lm.x * iw), int(lm.y * ih)
                    # Asegurar que el punto cae dentro de la imagen
                    if 0 <= x < iw and 0 <= y < ih:
                        face.append((x, y))
                faces.append(face)

        return img, faces


def main() -> None:
    mirror = True  # Mostrar vista espejo (selfie)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[Error] No se pudo abrir la cámara (índice 0). Revisa permisos en macOS.")
        return

    pTime = time.time()
    detector = FaceMeshDetector(max_faces=2)

    try:
        while True:
            success, img = cap.read()
            if not success or img is None:
                print("[Aviso] No se obtuvo frame de la cámara.")
                break

            if mirror:
                img = cv2.flip(img, 1)

            img, faces = detector.findFaceMesh(img, draw=True)

            # Mostrar cuántos rostros se detectaron
            if faces:
                cv2.putText(img, f'Rostros: {len(faces)}', (20, 50),
                            cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 255), 2)

            # Calcular FPS (con protección por dt muy pequeño)
            cTime = time.time()
            dt = cTime - pTime
            fps = 0.0 if dt <= 0 else 1.0 / dt
            pTime = cTime
            cv2.putText(img, f'FPS: {int(fps)}', (20, 90),
                        cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)

            cv2.imshow("Face Mesh", img)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord('q')):  # ESC o 'q'
                break
    finally:
        detector.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
