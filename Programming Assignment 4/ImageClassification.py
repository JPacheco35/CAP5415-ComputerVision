# John Pacheco
# Programming Assignment 4
# CAP 5415
# Fall 2023

import time
import torch
import torch.nn as nn
import torch.nn.functional as F


class CifarModels(nn.Module):
    def __init__(self, mode):
        super(CifarModels, self).__init__()

        # Define various layers here, such as in the tutorial example
        # self.conv1 = nn.Conv2D(...)

        # General Parameters
        '''MaxPooling Layer using 2x2 region'''
        self.maxPooling = nn.MaxPool2d(2, 2)

        '''ReLU Activation Layer'''
        self.reLU = nn.ReLU()


        # Model 1 Parameters
        self.mode1KernelSize = 5

        ''' Convolution Layer: Input is 3 (channels) Output is 6, Kernel Size is 5 '''
        self.convolution1 = nn.Conv2d(3, 6, self.mode1KernelSize)

        ''' Convolution Layer: Input is 6, Output is 16, Kernel Size is 5 '''
        self.convolution2 = nn.Conv2d(6, 16, self.mode1KernelSize)

        ''' Fully Connected Hidden Layer: Input is 400 (16 * 5 * 5), Output is 120 '''
        self.fc1 = nn.Linear(400, 120)

        ''' Fully Connected Hidden Layer: Input is 120, Output is 84 '''
        self.fc2 = nn.Linear(120, 84)

        ''' Final Output Layer: Input is 84, Output is 10 '''
        self.output = nn.Linear(84, 10)


        # Model 2 Parameters
        self.mode2KernelSize = 3

        ''' Convolution Layer: Input is 3 (channels) Output is 16, Kernel Size is 3 '''
        self.convolution4 = nn.Conv2d(3, 16, self.mode2KernelSize, padding=1)

        ''' Convolution Layer: Input is 16, Output is 32, Kernel Size is 3 '''
        self.convolution5 = nn.Conv2d(16, 32, self.mode2KernelSize, padding=1)

        ''' Convolution Layer: Input is 32, Output is 64, Kernel Size is 3 '''
        self.convolution6 = nn.Conv2d(32, 64, self.mode2KernelSize, padding=1)

        ''' Fully Connected Hidden Layer: Input is 1024 (64 * 4 * 4), Output is 512 '''
        self.fc3 = nn.Linear(1024, 512)

        ''' Fully Connected Hidden Layer: Input is 512, Output is 64 '''
        self.fc4 = nn.Linear(512, 64)

        ''' Final Output Layer: Input is 64, Output is 10 '''
        self.model2Output = nn.Linear(64, 10)


        # This will select the forward pass function based on mode for the CifarModels.
        # Based on the question, you have 5 modes available for step 1 to 5.
        # During creation of each CifarModels model, you will assign one of the valid mode.
        # This will fix the forward function (and the network graph) for the entire training/testing
        if mode == 1:
            self.forward = self.model_1
        elif mode == 2:
            self.forward = self.model_2
        else:
            print("Invalid mode ", mode, "selected. Select between 1-5")
            exit(0)


    # Model 1: 2 Convolution Layers, 3 Fully Connected Layers (Part 1)
    def model_1(self, x):

        # ======================================================================
        #
        # ----------------- YOUR CODE HERE ----------------------

        # Convolution Layer 1: Input = 3, Output = 6, apply Relu and then maxPooling
        x = self.convolution1(x)
        x = self.reLU(x)
        x = self.maxPooling(x)

        # Convolution Layer 2: Input = 6, Output = 16, apply Relu and then maxPooling
        x = self.convolution2(x)
        x = self.reLU(x)
        x = self.maxPooling(x)

        # Flatten shape to fix size
        x = x.view(-1, 400)

        # FCL Layer 1: Input = 400 Output = 120, apply Relu
        x = self.fc1(x)
        x = self.reLU(x)

        # FCL Layer 2: Input = 120 Output = 84, apply Relu
        x = self.fc2(x)
        x = self.reLU(x)

        # Final Output Layer: Input = 84 Output = 10, apply Relu
        x = self.output(x)
        x = self.reLU(x)
        return x

        # Uncomment the following return stmt once method implementation is done.
        # return  fcl
        # Delete line return NotImplementedError() once method is implemented.
        # return NotImplementedError()


    # Model 2: 3 Convolution Layers, 3 Fully Connected Layers (Part 2)
    def model_2(self, x):
        # ======================================================================
        #
        # ----------------- YOUR CODE HERE ----------------------

        # Convolution Layer 1: Input = 3, Output = 16, apply Relu and then maxPooling
        x = self.convolution4(x)
        x = self.reLU(x)
        x = self.maxPooling(x)

        # Convolution Layer 2: Input = 16, Output = 32, apply Relu and then maxPooling
        x = self.convolution5(x)
        x = self.reLU(x)
        x = self.maxPooling(x)

        # Convolution Layer 3: Input = 32, Output = 64, apply Relu and then maxPooling
        x = self.convolution6(x)
        x = self.reLU(x)
        x = self.maxPooling(x)

        # Flatten shape to fix size
        x = x.view(-1,1024)

        # FCL Layer 1: Input = 1024 Output = 512, apply Relu
        x = self.fc3(x)
        x = self.reLU(x)

        # FCL Layer 2: Input = 512 Output = 64, apply Relu
        x = self.fc4(x)
        x = self.reLU(x)

        # Final Output Layer: Input = 64 Output = 10, apply Relu
        x = self.model2Output(x)
        x = self.reLU(x)
        return x

        # Uncomment the following return stmt once method implementation is done.
        # return  fcl
        # Delete line return NotImplementedError() once method is implemented.
        # return NotImplementedError()