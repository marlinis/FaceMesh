import cv2
import mediapipe as mp
import time
import numpy as np


class FaceMeshExpression:
    def __init__(self, max_faces=1):
        self.mpDraw = mp.solutions.drawing_utils
        self.mpFaceMesh = mp.solutions.face_mesh
        self.faceMesh = self.mpFaceMesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=max_faces,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.drawSpec = self.mpDraw.DrawingSpec(color=(0, 255, 0),
                                                thickness=1,
                                                circle_radius=1)

    def detectExpressions(self, img, draw=True):
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = self.faceMesh.process(imgRGB)
        expression = "Desconocida"

        if results.multi_face_landmarks:
            for faceLms in results.multi_face_landmarks:
                ih, iw, ic = img.shape
                points = [(int(lm.x * iw), int(lm.y * ih)) for lm in faceLms.landmark]

                # --- Landmarks claves ---
                # Boca
                top_lip = points[13]
                bottom_lip = points[14]
                left_mouth = points[61]
                right_mouth = points[291]

                # Ojos
                left_eye_top = points[159]
                left_eye_bottom = points[145]
                right_eye_top = points[386]
                right_eye_bottom = points[374]

                # --- Medidas ---
                mouth_width = np.linalg.norm(np.array(left_mouth) - np.array(right_mouth))
                mouth_height = np.linalg.norm(np.array(top_lip) - np.array(bottom_lip))
                left_eye_height = np.linalg.norm(np.array(left_eye_top) - np.array(left_eye_bottom))
                right_eye_height = np.linalg.norm(np.array(right_eye_top) - np.array(right_eye_bottom))

                ratio_mouth = mouth_height / mouth_width
                ratio_eye = (left_eye_height + right_eye_height) / 2 / mouth_width

                # --- Heurística simple ---
                if ratio_mouth > 0.35:
                    expression = "Sorprendido 😮"
                elif ratio_mouth > 0.18:
                    expression = "Sonrisa 😀"
                else:
                    expression = "Neutral 😐"

                if draw:
                    self.mpDraw.draw_landmarks(img, faceLms,
                                               self.mpFaceMesh.FACEMESH_CONTOURS,
                                               self.drawSpec, self.drawSpec)

                    cv2.putText(img, f'Expresion: {expression}',
                                (30, 60), cv2.FONT_HERSHEY_PLAIN, 2,
                                (0, 255, 0), 2)

        return img, expression


def main():
    cap = cv2.VideoCapture(0)
    pTime = 0
    detector = FaceMeshExpression(max_faces=1)

    while True:
        success, img = cap.read()
        if not success:
            break

        img, expression = detector.detectExpressions(img)

        # FPS
        cTime = time.time()
        fps = 1 / (cTime - pTime)
        pTime = cTime
        cv2.putText(img, f'FPS: {int(fps)}', (20, 90),
                    cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)

        cv2.imshow("Face Mesh - Expresiones", img)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
