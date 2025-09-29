# John Pacheco
# Programming Assignment 3
# CAP 5415
# Fall 2023

from __future__ import print_function
import argparse
import os
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import argparse
import numpy as np
import matplotlib.pyplot as plt
import AutoEncoder


# Trains and Tests the FCL Model
def run_model1():

    # Run for 10 Epochs
    numEpochs = 10
    batchSize = 100

    # Load MNIST Datasets
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    train_dataset = datasets.MNIST('./data/', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data/', train=False, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=batchSize, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batchSize, shuffle=False)

    # Initialize Model
    model = AutoEncoder.AutoEncoderFCL()

    # Lose Function: Mean Square Error (MSE)
    criterion = nn.MSELoss()

    # Optimizer: Adam Optimizer, Learning Rate = 0.001
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # Train Model
    for epoch in range(1, numEpochs + 1):

        # Training Loss
        train_loss = 0.0

        # Training the Model
        for data in train_loader:

            # Get Image, compare values
            images, _ = data
            images = images.view(-1, 28 * 28).requires_grad_()

            # Reset Gradient
            optimizer.zero_grad()

            outputs = model(images)

            # Calculate Loss
            loss = criterion(outputs, images)
            loss.backward()

            # Update the Optimizer
            optimizer.step()

            # Calulate Training Loss
            train_loss += loss.item() * images.size(0)

        # Calculate Epoch's Average Loss
        train_loss = train_loss / len(train_loader)

        # Log Epoch Results
        print("------ EPOCH: %d/%d ------" % (epoch,numEpochs))
        print('Average Training Loss: {:.6f}'.format(train_loss))

    # Get Output Images
    dataiter = iter(test_loader)
    images, labels = next(dataiter)
    output = model(images.view(-1, 28 * 28))

    # Grab a sample of each digit
    sampleImages = np.array([[13, 2, 35, 18, 4, 52, 91, 26, 84, 92], [55, 5, 82, 18, 6, 15, 21, 41, 61, 9]])

    # Before/After of each of the 10 Digits (2 Samples for each digit)
    for j in range(1, 3):
        i = 0
        for sample_num in sampleImages[j - 1]:
            i += 1

            # Get Original Image
            rawImage = images[sample_num]
            imagePicture = rawImage.numpy().reshape(28, 28)
            label = labels[sample_num]

            # Plot Image
            plt.subplot(2, 10, i)
            plt.imshow(imagePicture, cmap='gray')
            plt.axis('off')

            # Get Reconstructed Image
            outputImage = output[sample_num]
            outputImage = torch.reshape(outputImage, (28, 28))
            outputImage = outputImage.detach().numpy()

            # Plot Image
            plt.subplot(2, 10, i + 10)
            plt.imshow(outputImage, cmap='gray')
            plt.axis('off')

        plt.savefig('FCLModel' + str(j) + '.png')


def run_model2():

    # Run for 10 Epochs
    numEpochs = 10
    batchSize = 100

    # Load MNIST Datasets
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    train_dataset = datasets.MNIST('./data/', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data/', train=False, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=batchSize, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batchSize, shuffle=False)

    # Initialize Model
    model = AutoEncoder.AutoEncoderConv()

    # Lose Function: Mean Square Error (MSE)
    criterion = nn.MSELoss()

    # Optimizer: Adam Optimizer, Learning Rate = 0.001
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(1, numEpochs + 1):

        # Training Loss
        train_loss = 0.0

        # Training the Model
        for data in train_loader:

            # Get Image, compare values
            images, _ = data

            # Reset Gradient
            optimizer.zero_grad()

            outputs = model(images)

            # Calculate Loss
            loss = criterion(outputs, images)
            loss.backward()

            # Update the Optimizer
            optimizer.step()

            # Calulate Training Loss
            train_loss += loss.item() * images.size(0)

        train_loss = train_loss / len(train_loader)

        # Log Epoch Results
        print("------ EPOCH: %d/%d ------" % (epoch,numEpochs))
        print('Average Training Loss: {:.6f}'.format(train_loss))


    # Get Output Images
    dataiter = iter(test_loader)
    images, labels = next(dataiter)
    output = model(images)

    # Grab a sample of each digit
    sampleImages = np.array([[13,2,35,18,4,52,91,26,84,92],[55,5,82,18,6,15,21,41,61,9]])

    # Before/After of each of the 10 Digits (2 Samples for each digit)
    for j in range (1,3):
        i = 0
        for sample_num in sampleImages[j-1]:
            i += 1

            # Get Original Image
            rawImage = images[sample_num]
            imagePicture = rawImage.numpy().reshape(28, 28)
            label = labels[sample_num]

            # Plot Image
            plt.subplot(2, 10, i)
            plt.imshow(imagePicture, cmap='gray')
            plt.axis('off')

            # Get Reconstructed Image
            outputImage = output[sample_num]
            outputImage = torch.reshape(outputImage, (28, 28))
            outputImage = outputImage.detach().numpy()

            # Plot Image
            plt.subplot(2, 10, i + 10)
            plt.imshow(outputImage, cmap='gray')
            plt.axis('off')

        plt.savefig('ConvModel'+str(j)+'.png')


if __name__ == '__main__':
    # Run FCL AutoEncoder Model
    print("Training Model 1:")
    run_model1()

    # Run Convolutional AutoEncoder Model
    print("\nTraining Model 2:")
    run_model2()