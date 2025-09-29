# John Pacheco
# Programming Assignment 5
# CAP 5415
# Fall 2023

import numpy as np
import cv2
import os
import matplotlib.pyplot as plt


"""
Method to run Otsu Thresholding on a given image
:param path : file path to image 
:param threshold: threshold value to use
:return: New Image with Otsu Thresholding Applied (located in same directory as this file)
"""
def otsuThresholding(path):
    # Load Image as Greyscale, then convert to NP Array
    testImage = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    finalImage = np.array(testImage)

    # Mean Weight is 1 / Total # of Pixels --- (length * width)
    meanWeight = 1.0 / (testImage.shape[0] * testImage.shape[1])

    # Get Histogram and Bins
    histogram, bins = np.histogram(testImage, np.array(range(0, 256)))

    # Initial Values
    finalThreshold = 0
    finalValue = -1

    # Runs from i = 0 ---> i = 254
    for i in bins[1:-1]:

        # Get Probabilities
        Prob1 = np.sum(histogram[:i]) * meanWeight
        Prob2 = np.sum(histogram[i:]) * meanWeight

        # Get Class Means
        Mean1 = np.mean(histogram[:i])
        Mean2 = np.mean(histogram[i:])

        # Calculate Between-Class-Variance
        BetweenClassVariance = Prob1 * Prob2 * (Mean1 - Mean2) ** 2

        '''DEBUG: Print all computed values'''
        # print("Prob1 = ", Prob1, "\tProb2 = ", Prob2)
        # print("Mean1 = ", Mean1, "\tMean2 = ", Mean2)
        # print("BetweenClassVariance for i = " + str(i) + " is: ", BetweenClassVariance)
        # print("---------------------------------------------------------------------------")

        # Compare Calculated Variance with Current Max Variance
        # Update Max Variance with Current Variance if it is larger
        if BetweenClassVariance > finalValue:
            finalThreshold = i
            finalValue = BetweenClassVariance

    '''DEBUG: Print final threshold value after the loop'''
    # print("Final Threshold = " + str(finalThreshold))
    # print("Final Value = " + str(finalValue))


    '''TESTING: Plot Image Histogram BEFORE Thresholding'''
    # fig = plt.figure(figsize=(15, 7))
    # plt.suptitle("Otsu Thresholding Histograms:")
    #
    # fig.add_subplot(1, 3, 1)
    # plt.title("Base Image (Threshold = " + str(finalThreshold) + ")")
    # plt.hist(finalImage, density = True, bins=25)
    # plt.ylabel('Frequency (%)')
    # plt.xlabel('Value')
    # plt.xlim([0, 255])
    # plt.axvline(x=finalThreshold,color='black',label="Threshold")
    # plt.tight_layout()


    # Every Pixel over finalThreshold -- White (255)
    finalImage[testImage > finalThreshold] = 255


    '''TESTING: Plot Image Histogram DURING Thresholding'''
    # fig.add_subplot(1, 3, 2)
    # plt.title("Max Applied Image (Threshold = " + str(finalThreshold) + ")")
    # plt.hist(finalImage, density = True, bins=25)
    # plt.ylabel('Frequency (%)')
    # plt.xlabel('Value')
    # plt.xlim([0, 255])
    # plt.axvline(x=finalThreshold,color='black',label='Threshold')
    # plt.tight_layout()


    # Every Pixel under finalThreshold -- Black (0)
    finalImage[testImage < finalThreshold] = 0


    '''TESTING: Plot Image Histogram AFTER Thresholding'''
    # fig.add_subplot(1, 3, 3)
    # plt.title("Final Image (Threshold = " + str(finalThreshold) + ")")
    # plt.hist(finalImage, density = True, bins=25)
    # plt.ylabel('Frequency (%)')
    # plt.xlabel('Value')
    # plt.xlim([0, 255])
    # plt.axvline(x=finalThreshold,color='black',label="Threshold")
    # plt.tight_layout()
    # plt.savefig(os.path.splitext(path)[0] + "OtsuHistograms.jpg")
    # plt.clf()


    # Write Output File, ie. test.jpg ---> testOtsuThreshold##.jpg
    cv2.imwrite(os.path.splitext(path)[0] + "OtsuThreshold" + str(int(finalThreshold)) + ".jpg", finalImage)

    # Show Final Result
    plt.show()

    return finalImage, finalThreshold