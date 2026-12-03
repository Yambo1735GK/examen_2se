import os
import random
import cv2


SRC_ROOT = r"C:\Users\DIV\Desktop\dataset_botellas"
DST_ROOT = r"C:\Users\DIV\Desktop\dataset 500"
TARGET_PER_CLASS = 500
IMG_SIZE = (128, 128)

clases = ["Fanta", "Powerade", "Salvieti", "Coca-Cola"]

for clase in clases:
    src_dir = os.path.join(SRC_ROOT, clase)
    dst_dir = os.path.join(DST_ROOT, clase)
    os.makedirs(dst_dir, exist_ok=True)

    archivos = []
    for nombre in os.listdir(src_dir):
        nombre_minus = nombre.lower()
        if nombre_minus.endswith(".jpg") or nombre_minus.endswith(".jpeg") or nombre_minus.endswith(".png"):
            archivos.append(nombre)

    total_actual = 0
    for nombre in archivos:
        if total_actual >= TARGET_PER_CLASS:
            break
        ruta_origen = os.path.join(src_dir, nombre)
        img = cv2.imread(ruta_origen)
        if img is None:
            continue
        img_red = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_AREA)
        nombre_salida = f"{clase}_{total_actual + 1:04d}.jpg"
        ruta_salida = os.path.join(dst_dir, nombre_salida)
        cv2.imwrite(ruta_salida, img_red)
        total_actual = total_actual + 1

    while total_actual < TARGET_PER_CLASS:
        base_nombre = random.choice(archivos)
        ruta_origen = os.path.join(src_dir, base_nombre)
        img = cv2.imread(ruta_origen)
        if img is None:
            continue

        alto, ancho = img.shape[:2]
        angulo = random.uniform(-12.0, 12.0)
        escala = random.uniform(0.88, 1.12)
        dx = random.uniform(-0.06 * ancho, 0.06 * ancho)
        dy = random.uniform(-0.06 * alto, 0.06 * alto)

        centro_x = ancho / 2.0
        centro_y = alto / 2.0
        matriz = cv2.getRotationMatrix2D((centro_x, centro_y), angulo, escala)
        matriz[0, 2] = matriz[0, 2] + dx
        matriz[1, 2] = matriz[1, 2] + dy

        img_aug = cv2.warpAffine(img, matriz, (ancho, alto), borderMode=cv2.BORDER_REPLICATE)
        alpha = random.uniform(0.85, 1.15)
        beta = random.uniform(-12.0, 12.0)
        img_aug = cv2.convertScaleAbs(img_aug, alpha=alpha, beta=beta)
        img_red = cv2.resize(img_aug, IMG_SIZE, interpolation=cv2.INTER_AREA)

        nombre_salida = f"{clase}_{total_actual + 1:04d}.jpg"
        ruta_salida = os.path.join(dst_dir, nombre_salida)
        cv2.imwrite(ruta_salida, img_red)
        total_actual = total_actual + 1