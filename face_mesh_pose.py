import cv2
import mediapipe as mp
import time
import numpy as np
import math


class FacePoseEstimator:
    def __init__(self, max_faces=1):
        self.mpDraw = mp.solutions.drawing_utils
        self.mpFaceMesh = mp.solutions.face_mesh
        self.faceMesh = self.mpFaceMesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=max_faces,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.drawSpec = self.mpDraw.DrawingSpec(color=(0, 255, 0), thickness=1, circle_radius=1)

        # Puntos clave del modelo facial (en 3D)
        self.face_3d_points_idx = [33, 263, 1, 61, 291, 199]  # ojos, nariz, boca, mentón

    def estimate_pose(self, img, draw=True):
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = self.faceMesh.process(imgRGB)
        ih, iw, _ = img.shape
        angles_text = ""

        if results.multi_face_landmarks:
            for faceLms in results.multi_face_landmarks:
                # Dibujar landmarks
                if draw:
                    self.mpDraw.draw_landmarks(img, faceLms,
                                               self.mpFaceMesh.FACEMESH_CONTOURS,
                                               self.drawSpec, self.drawSpec)

                face_2d = []
                face_3d = []

                for idx, lm in enumerate(faceLms.landmark):
                    if idx in self.face_3d_points_idx:
                        x, y = int(lm.x * iw), int(lm.y * ih)
                        face_2d.append([x, y])
                        face_3d.append([x, y, lm.z * 3000])

                face_2d = np.array(face_2d, dtype=np.float64)
                face_3d = np.array(face_3d, dtype=np.float64)

                # Matriz de cámara simulada
                focal_length = 1 * iw
                cam_matrix = np.array([[focal_length, 0, iw / 2],
                                       [0, focal_length, ih / 2],
                                       [0, 0, 1]])

                dist_matrix = np.zeros((4, 1), dtype=np.float64)

                # Resolver PnP
                success, rot_vec, trans_vec = cv2.solvePnP(face_3d, face_2d, cam_matrix, dist_matrix)
                rmat, _ = cv2.Rodrigues(rot_vec)
                angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)

                # Calcular ángulos
                yaw = angles[1] * 180 / math.pi
                pitch = angles[0] * 180 / math.pi
                roll = angles[2] * 180 / math.pi

                # Determinar orientación
                if yaw < -10:
                    orientation = "Izquierda ↩️"
                elif yaw > 10:
                    orientation = "Derecha ↪️"
                elif pitch < -10:
                    orientation = "Arriba ⬆️"
                elif pitch > 10:
                    orientation = "Abajo ⬇️"
                else:
                    orientation = "Frente 👀"

                angles_text = f"Yaw: {int(yaw)} | Pitch: {int(pitch)} | Roll: {int(roll)}"
                cv2.putText(img, orientation, (30, 60),
                            cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 255), 2)
                cv2.putText(img, angles_text, (30, 100),
                            cv2.FONT_HERSHEY_PLAIN, 1.8, (0, 255, 0), 2)

        return img, angles_text


def main():
    cap = cv2.VideoCapture(0)
    pTime = 0
    detector = FacePoseEstimator(max_faces=1)

    while True:
        success, img = cap.read()
        if not success:
            break

        img, pose_info = detector.estimate_pose(img)

        # FPS
        cTime = time.time()
        fps = 1 / (cTime - pTime)
        pTime = cTime
        cv2.putText(img, f'FPS: {int(fps)}', (20, 130),
                    cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)

        cv2.imshow("Face Mesh - Pose Estimation", img)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
