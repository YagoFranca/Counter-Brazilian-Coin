import cv2
import numpy as np
import time

video = cv2.VideoCapture(0)  # ou o caminho do vídeo

def preProcess(img):
    imgPre = cv2.GaussianBlur(img, (5,5), 3)
    imgPre = cv2.Canny(imgPre, 90, 140)
    kernel = np.ones((4,4), np.uint8)
    imgPre = cv2.dilate(imgPre, kernel, iterations=2)
    imgPre = cv2.erode(imgPre, kernel, iterations=1)
    return imgPre

while True:
    ret, img = video.read()
    if not ret:
        break

    img = cv2.resize(img, (640, 480))
    imgPre = preProcess(img)
    contours, _ = cv2.findContours(imgPre, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    recortes = []  # lista para guardar os recortes

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 2000:
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
            recortes.append(img[y:y+h, x:x+w])  # guarda o recorte

    cv2.imshow('IMG', img)
    cv2.imshow('IMG PRE', imgPre)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        for i, rec in enumerate(recortes):
            filename = f"recorte_{int(time.time())}_{i}.jpg"
            cv2.imwrite(filename, rec)
            print(f"📸 Recorte salvo como {filename}")

    if key == 27:  # ESC para sair
        break

video.release()
cv2.destroyAllWindows()
