# John Pacheco
# Programming Assignment 5
# CAP 5415
# Fall 2023
import os

import cv2
import matplotlib.pyplot as plt
from imageBinarization import imageBinarization
from otsuThresholding import otsuThresholding


''' Main Method, runs Image Binarization and Otsu Thresholding, outputs graph comparing the 2 results '''
if __name__ == '__main__':

    # Get Input Image Path and Threshold Value from User
    inputFile = str(input("Enter the Absolute Path of your image: "))
    threshold = int(input("Enter Threshold Value [0-255]: "))

    # Run Simple Image Binarization
    result1 = imageBinarization(inputFile,threshold)

    # Run Otsu Thresholding
    result2,otsuThreshold = otsuThresholding(inputFile)

    # Graph the Results
    fig = plt.figure(figsize=(20, 7))
    plt.suptitle("Results:")

    # Add Image Binarization Results
    fig.add_subplot(1, 2, 1)
    plt.title("Image Binarization (Threshold = " + str(threshold) + ")")
    plt.imshow(cv2.cvtColor(result1, cv2.COLOR_BGR2RGB))
    plt.tight_layout()

    # Add Otsu Thresholding Results
    fig.add_subplot(1, 2, 2)
    plt.title("Otsu Thresholding (Calculated Threshold = " + str(otsuThreshold) + ")")
    plt.imshow(cv2.cvtColor(result2, cv2.COLOR_BGR2RGB))
    plt.tight_layout()

    # Save Final Image
    plt.savefig(os.path.splitext(inputFile)[0] + "results.jpg")