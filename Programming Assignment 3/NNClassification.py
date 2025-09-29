# John Pacheco
# Programming Assignment 3
# CAP 5415
# Fall 2023

from numpy import load
import numpy as np
import matplotlib.pyplot as plt
import statistics
import time
import scipy
from scipy import ndimage
from sklearn import datasets, svm, metrics
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_digits

# L2 Norm Function
'''Input: Actual Value, Predicted Value'''
'''Output: L2 Norm of those 2 values'''
def l2Norm(actual_value, predicted_value):
    diff = actual_value - predicted_value
    return np.sum(diff * diff)


# Nearest Neighbor Classifier (K=1)
'''Input: Training Datasets  '''
'''Output: Digit Prediction (integer)'''
def nearestNeighbor(testSample, trainingData, imageClasses):

    # Store all l2Norm Values
    l2Norms = np.zeros([len(trainingData), 1])

    # Calculate all the L2 Norms between training data (trainingData) to test sample (predictValue)
    i = 0
    for train in trainingData:
        l2Norms[i] = l2Norm(train, testSample)
        i = i + 1

    '''TESTING CODE'''
    # print(l2Norms)
    # print(imageClasses)
    # print("----Line----")

    # Calculate the Predicted Digit Class by using the closest training sample (minimum value of L2Norms)
    return imageClasses[np.argmin(l2Norms)]


# K-Nearest Neighbor Classifier
'''Input: Training Datasets and the K-Value'''
'''Output: Prediction Digit(integer)'''
def kNearestNeighbor(testSample, trainingData, imageClasses, k):

    # Store all l2Norm Values
    l2Norms = np.zeros([len(trainingData), 1])

    # Calculate all the L2 Norms
    i = 0
    for train in trainingData:
        l2Norms[i] = l2Norm(train, testSample)
        i = i + 1

    # Sort by lowest to highest and get the indices of the K-lowest L2Norms
    minimumIndices = l2Norms[:, 0].argsort()[:k]

    # get the K prediction digits
    predictDigits = imageClasses[minimumIndices]

    # Remove Duplicate Digits, Count number of occurrences for each digit class
    predictDigits, frequencies = np.unique(predictDigits, return_counts=True)

    '''TESTING CODE'''
    # print(predictDigits)
    # print(unique)
    # print(counts)
    # print("----Line----")

    # Final Prediction is the most frequent prediction digit
    return predictDigits[np.argmax(frequencies)]


# Main Function
if __name__ == '__main__':

    # How many images to test
    numTests = 500

    # Load NMSINT Dataset
    dataset = load_digits()

    # Fix Image Size
    numSamples = len(dataset.images)
    data = dataset.images.reshape((numSamples, -1))

    # Use Only 500 Samples, Note: total dataset size is 1797
    Training, testingSamples, imageClasses, actualDigits = train_test_split(data, dataset.target, test_size=(numTests / numSamples), shuffle=False)

    '''-------------------------------------------------------------------------------------------------------------'''

    # Run Nearest-Neighbor Model
    numCorrect = 0

    # Run 500 tests
    for i in range(len(actualDigits)):

        predictionDigit = nearestNeighbor(testingSamples[i, :], Training, imageClasses)
        
        if (predictionDigit == actualDigits[i]):
            numCorrect += 1

    # Calculate Final Percentage
    percentageCorrect = numCorrect / numTests
    print('Nearest Neighbor Final Accuracy ---- %.2f%%' % (percentageCorrect * 100))

    '''------------------------------------------------------------------------------------------------------------'''

    # Run K-Nearest Neighbor Tests for K = 3,5,7
    # kValues = [3,5,7,99,145,257,383,499]
    kValues = [3,5,7]
    for k in kValues:

        # Reset Correct Counter and Accuracy
        numCorrect = 0
        percentageCorrect = 0

        # Run 500 tests
        for i in range(len(actualDigits)):

            predictionDigit = kNearestNeighbor(testingSamples[i, :], Training, imageClasses, k)

            if (predictionDigit == actualDigits[i]):
                numCorrect += 1

        # Calculate Final Percentage
        percentageCorrect = numCorrect / numTests
        print('K-Nearest Neighbor Final Accuracy (k = %d) ---- %.2f%%' % (k, percentageCorrect * 100))