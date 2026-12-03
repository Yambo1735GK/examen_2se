import os
import cv2
import numpy as np


INPUT_ROOT = r"D:\dataset 500"
OUTPUT_ROOT = r"D:\dataset_preparado_hsv"
MODO_COLOR = "HSV"
IMG_SIZE = (128, 128)
MIN_VARIANZA_LAPLACIANO = 25.0
MIN_BRILLO_MEDIO = 15.0

clases = ["Fanta", "Powerade", "Salvieti", "Coca-Cola"]

for clase in clases:
    carpeta_in = os.path.join(INPUT_ROOT, clase)
    carpeta_out = os.path.join(OUTPUT_ROOT, clase)
    os.makedirs(carpeta_out, exist_ok=True)

    archivos = sorted(os.listdir(carpeta_in))
    guardadas = 0

    for nombre in archivos:
        nombre_bajo = nombre.lower()
        es_imagen = (
            nombre_bajo.endswith(".jpg")
            or nombre_bajo.endswith(".jpeg")
            or nombre_bajo.endswith(".png")
        )
        if not es_imagen:
            continue

        ruta_in = os.path.join(carpeta_in, nombre)
        img_bgr = cv2.imread(ruta_in)
        if img_bgr is None:
            continue

        gris = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        brillo_medio = float(np.mean(gris))
        if brillo_medio < MIN_BRILLO_MEDIO:
            continue

        laplaciano = cv2.Laplacian(gris, cv2.CV_64F)
        varianza_nitidez = float(laplaciano.var())
        if varianza_nitidez < MIN_VARIANZA_LAPLACIANO:
            continue

        img_red = cv2.resize(img_bgr, IMG_SIZE, interpolation=cv2.INTER_AREA)

        if MODO_COLOR == "RGB":
            img_final = cv2.cvtColor(img_red, cv2.COLOR_BGR2RGB)
            img_guardar = cv2.cvtColor(img_final, cv2.COLOR_RGB2BGR)
        elif MODO_COLOR == "HSV":
            img_final = cv2.cvtColor(img_red, cv2.COLOR_BGR2HSV)
            img_guardar = img_final
        elif MODO_COLOR == "GRAY":
            img_final = cv2.cvtColor(img_red, cv2.COLOR_BGR2GRAY)
            img_guardar = img_final
        else:
            raise ValueError("MODO_COLOR no soportado")

        guardadas = guardadas + 1
        nombre_salida = f"{clase}_{guardadas:04d}.png"
        ruta_out = os.path.join(carpeta_out, nombre_salida)
        cv2.imwrite(ruta_out, img_guardar)

    print(f"Clase {clase}: {guardadas} imagenes guardadas en {carpeta_out}")