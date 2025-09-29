# John Pacheco
# Programming Assignment 2
# CAP 5415
# Fall 2023

import time
import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvNet(nn.Module):
    def __init__(self, mode):
        super(ConvNet, self).__init__()

        # Define various layers here, such as in the tutorial example
        # self.conv1 = nn.Conv2D(...)

        # Parameters for Mode 1
        self.inputSize = 28 * 28
        self.hiddenLayerSize = 100
        self.outputSize = 10

        '''Sigmoid Activation Layer'''
        self.sigmoid = torch.nn.Sigmoid()

        ''' Fully Connected Hidden Layer: Input is 784, Output is 100 '''
        self.fc1 = nn.Linear(self.inputSize,self.hiddenLayerSize)

        '''Final Output Layer: Input is 100, Output is 10'''
        self.output = nn.Linear(self.hiddenLayerSize,self.outputSize)


        # Parameters for Mode 2
        self.kernelSize = 5
        self.numKernels = 40

        ''' Fully Connected Hidden Layer: Input is 640, Output is 100 '''
        self.fc2 = nn.Linear(self.numKernels * 4 * 4,self.hiddenLayerSize)

        '''Convolution Layer #1: Input is 1, Output is 20, Kernel Size is 5'''
        self.convolution1 = nn.Conv2d(1, 20,self.kernelSize)

        '''Convolution Layer #2: Input is 20, Output is 40, Kernel Size is 5'''
        self.convolution2 = nn.Conv2d(20,self.numKernels,self.kernelSize)

        '''MaxPooling Layer using 2x2 region'''
        self.maxPooling = nn.MaxPool2d(2)


        # Parameters for Mode 3
        '''ReLU Activation Layer'''
        self.reLU = nn.ReLU()


        # Parameters for Mode 4
        ''' Fully Connected Hidden Layer: Input is 640, Output is 248 '''
        self.fc3 = nn.Linear(self.numKernels * 4 * 4,248)

        ''' Fully Connected Hidden Layer: Input is 248, Output is 100 '''
        self.fc4 = nn.Linear(248,self.hiddenLayerSize)


        # Parameters for Mode 5
        self.mode5LayerSize = 1000

        ''' Fully Connected Hidden Layer: Input is 640, Output is 1000 '''
        self.fc5 = nn.Linear(self.numKernels * 4 * 4,self.mode5LayerSize)

        ''' Fully Connected Hidden Layer: Input is 1000, Output is 248 '''
        self.fc6 = nn.Linear(self.mode5LayerSize,248)

        ''' Fully Connected Hidden Layer: Input is 248, Output is 100 '''
        self.fc7 = nn.Linear(248,self.hiddenLayerSize)

        '''Dropout Regularization Layer, Rate = 0.5'''
        self.dropOut = nn.Dropout(0.5)


        # This will select the forward pass function based on mode for the ConvNet.
        # Based on the question, you have 5 modes available for step 1 to 5.
        # During creation of each ConvNet model, you will assign one of the valid mode.
        # This will fix the forward function (and the network graph) for the entire training/testing
        if mode == 1:
            self.forward = self.model_1
        elif mode == 2:
            self.forward = self.model_2
        elif mode == 3:
            self.forward = self.model_3
        elif mode == 4:
            self.forward = self.model_4
        elif mode == 5:
            self.forward = self.model_5
        else:
            print("Invalid mode ", mode, "selected. Select between 1-5")
            exit(0)

    # Baseline model. step 1
    def model_1(self, X):
        # ======================================================================
        # One fully connected layer.
        #
        # ----------------- YOUR CODE HERE ----------------------

        # Flatten shape to fix size
        X = X.view(X.size(0), -1)

        # Layer 1: Input = 784, Output = 100, apply sigmoid
        X = self.fc1(X)
        X = self.sigmoid(X)

        # Output Layer: Input = 100. Output = 10
        X = self.output(X)
        return X

        # Uncomment the following return stmt once method implementation is done.
        # return  fcl
        # Delete line return NotImplementedError() once method is implemented.
        # return NotImplementedError()


    # Use two convolutional layers. step 2
    def model_2(self, X):
        # ======================================================================
        # Two convolutional layers + one fully connnected layer.
        #
        # ----------------- YOUR CODE HERE ----------------------

        # Convolution Layer 1: Input = 1, Output 20, Apply sigmoid then MaxPooling
        X = self.convolution1(X)
        X = self.sigmoid(X)
        X = self.maxPooling(X)

        # Convolution Layer 2: Input = 20, Output 40, Apply sigmoid then MaxPooling
        X = self.convolution2(X)
        X = self.sigmoid(X)
        X = self.maxPooling(X)


        # Flatten shape to fix size
        X = X.view(X.size(0), -1)

        # Layer 2: Input = 640, Output = 100, apply sigmoid
        X = self.fc2(X)
        X = self.sigmoid(X)

        # Output Layer: Input = 100, Output = 10
        X = self.output(X)
        return X

        # Uncomment the following return stmt once method implementation is done.
        # return  fcl
        # Delete line return NotImplementedError() once method is implemented.
        # return NotImplementedError()


    # Replace sigmoid with ReLU. step 3
    def model_3(self, X):
        # ======================================================================
        # Two convolutional layers + one fully connected layer, with ReLU.
        #
        # ----------------- YOUR CODE HERE ----------------------

        # Convolution Layer 1: Input = 1, Output 20, Apply ReLU then MaxPooling
        X = self.convolution1(X)
        X = self.reLU(X)
        X = self.maxPooling(X)

        # Convolution Layer 2: Input = 20, Output 40, Apply ReLU then MaxPooling
        X = self.convolution2(X)
        X = self.reLU(X)
        X = self.maxPooling(X)


        # Flatten shape to fix size
        X = X.view(X.size(0), -1)

        # Layer 2: Input = 640, Output = 100, apply ReLU
        X = self.fc2(X)
        X = self.reLU(X)

        # Output Layer: Input = 100, Output = 10
        X = self.output(X)
        return X

        # Uncomment the following return stmt once method implementation is done.
        # return  fcl
        # Delete line return NotImplementedError() once method is implemented.
        # return NotImplementedError()


    # Add one extra fully connected layer. step 4
    def model_4(self, X):
        # ======================================================================
        # Two convolutional layers + two fully connected layers, with ReLU.
        #
        # ----------------- YOUR CODE HERE ----------------------

        # Convolution Layer 1: Input = 1, Output 20, Apply ReLU then MaxPooling
        X = self.convolution1(X)
        X = self.reLU(X)
        X = self.maxPooling(X)

        # Convolution Layer 2: Input = 20, Output 40, Apply ReLU then MaxPooling
        X = self.convolution2(X)
        X = self.reLU(X)
        X = self.maxPooling(X)

        # Flatten shape to fix size
        X = X.view(X.size(0), -1)

        # Layer 3: Input = 640, Output = 248, apply ReLU
        X = self.fc3(X)
        X = self.reLU(X)

        # Layer 4: Input = 248, Output = 100, apply ReLU
        X = self.fc4(X)
        X - self.reLU(X)

        # Output Layer: Input = 100. Output = 10
        X = self.output(X)
        return X

        # Uncomment the following return stmt once method implementation is done.
        # return  fcl
        # Delete line return NotImplementedError() once method is implemented.
        # return NotImplementedError()


    # Use Dropout now. step 5
    def model_5(self, X):
        # ======================================================================
        # Two convolutional layers + two fully connected layers, with ReLU.
        # and  + Dropout.
        #
        # ----------------- YOUR CODE HERE ----------------------

        # Convolution Layer 1: Input = 1, Output 20, Apply ReLU then MaxPooling
        X = self.convolution1(X)
        X = self.reLU(X)
        X = self.maxPooling(X)

        # Convolution Layer 2: Input = 20, Output 40, Apply ReLU then MaxPooling
        X = self.convolution2(X)
        X = self.reLU(X)
        X = self.maxPooling(X)

        # Apply Dropout Regularization
        X = self.dropOut(X)

        # Flatten shape to fix size
        X = X.view(X.size(0), -1)

        # Layer 5: Input = 640, Output = 1000, apply ReLU and Dropout
        X = self.fc5(X)
        X = self.reLU(X)
        X = self.dropOut(X)

        # Layer 6: Input = 1000, Output = 248, apply ReLU and Dropout
        X = self.fc6(X)
        X = self.reLU(X)
        X = self.dropOut(X)

        # Layer 7: Input = 248, Output = 100, apply ReLU and Dropout
        X = self.fc7(X)
        X = self.reLU(X)
        X = self.dropOut(X)

        # Output Layer: Input = 100. Output = 10
        X = self.output(X)
        return X

        # Uncomment the following return stmt once method implementation is done.
        # return  fcl
        # Delete line return NotImplementedError() once method is implemented.
        # return NotImplementedError()