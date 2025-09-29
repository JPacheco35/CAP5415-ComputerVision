# John Pacheco
# Programming Assignment 5
# CAP 5415
# Fall 2023

import numpy as np
import cv2
import os
import matplotlib.pyplot as plt


"""
Method to run Image Binarization on a given image
:param path : file path to image 
:param threshold: threshold value to use
:return: New Image with Binarization Applied (located in same directory as this file)
"""
def imageBinarization(path,threshold):

    # Load Image as Greyscale, then convert to NP Array
    testImage = cv2.imread(path,cv2.IMREAD_GRAYSCALE)
    finalImage = np.array(testImage)


    '''TESTING: Plot Image Histogram BEFORE Thresholding'''
    # fig = plt.figure(figsize=(15, 7))
    # plt.suptitle("Image Binarization Histograms:")
    #
    # fig.add_subplot(1, 3, 1)
    # plt.title("Base Image (Threshold = " + str(threshold) + ")")
    # plt.hist(finalImage, density = True, bins=25)
    # plt.ylabel('Frequency (%)')
    # plt.xlabel('Value')
    # plt.xlim([0, 255])
    # plt.axvline(x=threshold,color='black',label="Threshold")
    # plt.tight_layout()


    # Every Pixel over Threshold -- White (255)
    finalImage[testImage > threshold] = 255

    # This section is only used during testing if you want to observe the Histogram after the hi value pixels have been set to max


    '''TESTING: Plot Image Histogram DURING Thresholding'''
    # fig.add_subplot(1, 3, 2)
    # plt.title("Max Applied Image (Threshold = " + str(threshold) + ")")
    # plt.hist(finalImage, density = True, bins=25)
    # plt.ylabel('Frequency (%)')
    # plt.xlabel('Value')
    # plt.xlim([0, 255])
    # plt.axvline(x=threshold,color='black',label='Threshold')
    # plt.tight_layout()


    # Every Pixel under Threshold -- Black (0)
    finalImage[testImage < threshold] = 0

    # This section is only used during testing if you want to observe the Histogram after binary is complete


    '''TESTING: Plot Image Histogram AFTER Thresholding'''
    # fig.add_subplot(1, 3, 3)
    # plt.title("Final Image (Threshold = " + str(threshold) + ")")
    # plt.hist(finalImage, density = True, bins=25)
    # plt.ylabel('Frequency (%)')
    # plt.xlabel('Value')
    # plt.xlim([0, 255])
    # plt.axvline(x=threshold,color='black',label="Threshold")
    # plt.tight_layout()
    # plt.savefig(os.path.splitext(path)[0] + "BinaryHistograms.jpg")
    # plt.clf()


    # Write Output File, ie. test.jpg ---> testBinaryThreshold##.jpg
    cv2.imwrite(os.path.splitext(path)[0] + "BinaryThreshold" + str(int(threshold)) + ".jpg",finalImage)

    # Show Final Result
    plt.show()

    return finalImage