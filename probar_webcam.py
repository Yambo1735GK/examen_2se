import cv2
import numpy as np
import tensorflow as tf


RUTA_MODELO = r"modelo_botellas_rgb.keras"
TAM_IMG = (128, 128)
CLASES = ["Coca-Cola", "Fanta", "Powerade", "Salvietti"]

modelo = tf.keras.models.load_model(RUTA_MODELO)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("No se pudo abrir la camara")

while True:
    ok, frame = cap.read()
    if not ok:
        continue

    img_red = cv2.resize(frame, TAM_IMG, interpolation=cv2.INTER_AREA)
    img_rgb = cv2.cvtColor(img_red, cv2.COLOR_BGR2RGB)
    entrada = np.expand_dims(img_rgb.astype(np.float32), axis=0)

    predicciones = modelo.predict(entrada, verbose=0)
    probs = predicciones[0]

    mejor_idx = 0
    mejor_valor = float(probs[0])
    for i in range(1, len(probs)):
        valor_actual = float(probs[i])
        if valor_actual > mejor_valor:
            mejor_valor = valor_actual
            mejor_idx = i

    marca_predicha = CLASES[mejor_idx]
    confianza = mejor_valor * 100.0

    pantalla = frame.copy()
    texto = f"{marca_predicha}: {confianza:.1f}% | [q] salir"
    cv2.putText(pantalla, texto, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0), 2)
    cv2.imshow("Webcam Botellas", pantalla)

    tecla = cv2.waitKey(1) & 0xFF
    if tecla == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()