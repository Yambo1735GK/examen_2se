import os
import time
import cv2


BASE_DIR = r"D:\dataset_botellas"
MARCA = "marca_2"
TOTAL_FOTOS = 200
INTERVALO_SEG = 0.8

out_dir = os.path.join(BASE_DIR, MARCA)
os.makedirs(out_dir, exist_ok=True)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("No se pudo abrir la camara")

archivos_existentes = os.listdir(out_dir)
contador_previo = 0
for nombre in archivos_existentes:
    nombre_minus = nombre.lower()
    if nombre_minus.endswith(".jpg") or nombre_minus.endswith(".png"):
        contador_previo = contador_previo + 1

capturadas = 0
pausado = False
ultimo_tiempo = time.time()

while capturadas < TOTAL_FOTOS:
    ok, frame = cap.read()
    if not ok:
        continue

    ahora = time.time()
    if not pausado and (ahora - ultimo_tiempo) >= INTERVALO_SEG:
        indice = contador_previo + capturadas + 1
        nombre_archivo = f"{MARCA}_{indice:04d}.jpg"
        ruta_archivo = os.path.join(out_dir, nombre_archivo)
        cv2.imwrite(ruta_archivo, frame)
        capturadas = capturadas + 1
        ultimo_tiempo = ahora

    vista = frame.copy()
    estado = "PAUSADO" if pausado else "CAPTURANDO"
    texto = f"{MARCA} | {capturadas}/{TOTAL_FOTOS} | {estado} | [p] pausa [q] salir"
    cv2.putText(vista, texto, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 180, 0), 2)
    cv2.imshow("Captura Botellas", vista)

    tecla = cv2.waitKey(1) & 0xFF
    if tecla == ord("q"):
        break
    elif tecla == ord("p"):
        pausado = not pausado
        ultimo_tiempo = time.time()

cap.release()
cv2.destroyAllWindows()