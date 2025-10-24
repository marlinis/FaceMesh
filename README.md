# Face Mesh básico con MediaPipe + OpenCV

Pequeña demo que detecta malla facial (468 landmarks) en tiempo real usando la webcam. Diferentes formas de mostrarlo

- Clase reutilizable `FaceMeshDetector` para usar MediaPipe Face Mesh.
- Ventana con conteo de rostros y FPS.
- Vista espejo opcional (activada por defecto).

## Requisitos

- Python 3.10 o 3.11 recomendado (macOS).
- Paquetes: `mediapipe`, `opencv-python`, `numpy` (ver `requirements.txt`).

## Instalación (zsh en macOS)

```zsh
# 1) Crear y activar entorno virtual (opcional pero recomendado)
python3 -m venv .venv
source .venv/bin/activate

# 2) Instalar dependencias
pip install -U pip

```

## Permisos de cámara en macOS
Si al ejecutar no se abre la cámara, revisa:

- Preferencias del Sistema > Seguridad y privacidad > Privacidad > Cámara.
- Asegúrate de dar permiso a la app de terminal/VS Code que estés usando.

También verifica que otro programa no esté usando la cámara.

## Ejecutar

```zsh
python face_mesh_basic.py
```

- Pulsa `q` o `Esc` para salir.
- La ventana muestra el número de rostros detectados y los FPS.

## Notas y solución de problemas

- Si usas Apple Silicon (M1/M2), las ruedas de `mediapipe` y `opencv-python` recientes funcionan bien con Python 3.10/3.11.
- Si tienes conflictos con GUI, asegúrate de instalar `opencv-python` (no `-headless`) para poder abrir ventanas.
- Si la imagen aparece invertida, puedes desactivar la vista espejo editando la variable `mirror` en `main()`.
- El script valida que la cámara se abra correctamente y libera recursos aunque ocurra una excepción.
