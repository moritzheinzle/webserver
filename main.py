import cv2
import numpy as np
from matplotlib import pyplot as plt

image_path = "00099.jpg"
threshold_value = 100
target_size = (512, 512)  # width, height, change as needed
# Bild laden
img = cv2.imread(image_path)
if img is None:
    print("Fehler: Bild konnte nicht geladen werden.")
    exit()

# Bildgröße anpassen
img = cv2.resize(img, target_size)

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Threshold
_, binary = cv2.threshold(gray, threshold_value, 255, cv2.THRESH_BINARY)
binary = cv2.bitwise_not(binary)

kernel = np.ones((3, 3), np.uint8)
clean = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel, iterations=1)

contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

areas = [cv2.contourArea(c) for c in contours]
mask = np.zeros_like(clean)

if areas:
    max_idx = np.argmax(areas)
    cv2.drawContours(mask, [contours[max_idx]], -1, 255, -1)

clean = mask
hist,bins = np.histogram(img.ravel(),256,[0,256])

img = cv2.imread('00188.jpg', cv2.IMREAD_COLOR)

color = ('b','g','r')
for i,col in enumerate(color):
    histr = cv2.calcHist([img],[i],None,[256],[0,256])
    plt.plot(histr,color = col)
    plt.xlim([0,256])
plt.show()

# Anzeigen
cv2.imshow("Original", img)
cv2.imshow("Binary", binary)
cv2.imshow("Geglaettet", clean)

print("Drücke 'q' zum Beenden.")
while True:
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()
