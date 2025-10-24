import cv2
import mediapipe as mp
import time


class FaceMeshDetector:
    def __init__(self,
                 static_mode=False,
                 max_faces=2,
                 min_detection_confidence=0.5,
                 min_tracking_confidence=0.5):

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

    def findFaceMesh(self, img, draw=True):
        """
        Detecta la malla facial y retorna la imagen procesada y los puntos detectados.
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
                ih, iw, ic = img.shape
                for lm in faceLms.landmark:
                    x, y = int(lm.x * iw), int(lm.y * ih)
                    face.append((x, y))
                faces.append(face)

        return img, faces


def main():
    cap = cv2.VideoCapture(0)
    pTime = 0
    detector = FaceMeshDetector(max_faces=2)

    while True:
        success, img = cap.read()
        if not success:
            break

        img, faces = detector.findFaceMesh(img)

        # Mostrar cuántos rostros se detectaron
        if faces:
            cv2.putText(img, f'Rostros: {len(faces)}', (20, 50),
                        cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 255), 2)

        # Calcular FPS
        cTime = time.time()
        fps = 1 / (cTime - pTime)
        pTime = cTime
        cv2.putText(img, f'FPS: {int(fps)}', (20, 90),
                    cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)

        cv2.imshow("Face Mesh", img)
        if cv2.waitKey(1) & 0xFF == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
