import cv2
import numpy as np
import matplotlib.pyplot as plt

#Load Images
iron = cv2.imread("iron_man_noisy.jpg", cv2.IMREAD_GRAYSCALE)
scenery = cv2.imread("scenary_noise.jpg")

#IRON MAN
#Median filter removes salt noise
iron_median = cv2.medianBlur(iron, 3)

#Morphological Closing (preserves lines better than opening)
kernel = np.ones((3,3), np.uint8)
iron_clean = cv2.morphologyEx(iron_median, cv2.MORPH_CLOSE, kernel)

#SCENERY
#Median filter for impulse noise
scenery_median = cv2.medianBlur(scenery, 5)

#Non-local means denoising
scenery_clean = cv2.fastNlMeansDenoisingColored(scenery_median, None, h=12, hColor=12, templateWindowSize=7, searchWindowSize=21)

#Saving Results
cv2.imwrite("iron_man_clean.jpg", iron_clean)
cv2.imwrite("scenary_clean.jpg", scenery_clean)

