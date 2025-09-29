# John Pacheco
# Programming Assignment 3
# CAP 5415
# Fall 2023

import torch.nn as nn

# AutoEncoder using Fully Connected Layers (FCLs)
class AutoEncoderFCL(nn.Module):
    def __init__(self):
        super(AutoEncoderFCL, self).__init__()

        # Input Image --> encodeLayer1 --> encodeLayer2 --> decodeLayer1 --> decodeLayer2 --> Output Image

        '''ReLU Activation Layer'''
        self.relu = nn.ReLU()

        '''Encoding Layers'''
        self.encodeLayer1 = nn.Linear(in_features=784, out_features=256)
        self.encodeLayer2 = nn.Linear(in_features=256, out_features=128)

        '''Decoding Layers'''
        self.decodeLayer1 = nn.Linear(in_features=128, out_features=256)
        self.decodeLayer2 = nn.Linear(in_features=256, out_features=784)


    # Model 1: AutoEncoder with Fully Connected Layers (FCLs)
    def forward(self, X):

        # Image to Encoding Layer 1
        X = self.encodeLayer1(X)
        X = self.relu(X)

        # Encoding Layer 1 to Encoding Layer 2
        X = self.encodeLayer2(X)
        X = self.relu(X)

        # Encoding Layer 2 to Decoding Layer 1
        X = self.decodeLayer1(X)
        X = self.relu(X)

        # Decoding Layer 2 to Output Image
        X = self.decodeLayer2(X)
        X = self.relu(X)

        return X


# AutoEncoder using Convolution Layers
class AutoEncoderConv(nn.Module):
    def __init__(self):
        super(AutoEncoderConv, self).__init__()

        '''ReLU Activation Layer'''
        self.relu = nn.ReLU()

        '''MaxPooling Layer, uses 2x2 kernel'''
        self.maxPool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Input Image --> convEncodeLayer1 --> convEncodeLayer2 --> convDecodeLayer1 --> convDecodeLayer2 -->
        # --> convDecodeLayer3 --> Output Image

        '''Upsampling Layer: Doubles Resolution (x2)'''
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')

        '''Encoding Layers'''
        self.convEncodeLayer1 = nn.Conv2d(in_channels=1, out_channels=4, kernel_size=3, padding=1)
        self.convEncodeLayer2 = nn.Conv2d(in_channels=4, out_channels=16, kernel_size=3, padding=1)

        '''Decoding Layers'''
        self.convDecodeLayer1 = nn.ConvTranspose2d(in_channels=16, out_channels=4, kernel_size=3, padding=1)
        self.convDecodeLayer2 = nn.ConvTranspose2d(in_channels=4, out_channels=1, kernel_size=3, padding=1)
        self.convDecodeLayer3 = nn.ConvTranspose2d(in_channels=1, out_channels=1, kernel_size=3, padding=1)

    # Model 2: Convolutional AutoEncoder
    def forward(self, X):
        # Input Image to Encoding Layer #1
        X = self.convEncodeLayer1(X)
        X = self.relu(X)
        X = self.maxPool(X)

        # Encoding Layer #1 to Encoding Layer #2
        X = self.convEncodeLayer2(X)
        X = self.relu(X)
        X = self.maxPool(X)

        # Encoding Layer #2 to Decoding Layer #1
        X = self.convDecodeLayer1(X)
        X = self.relu(X)
        X = self.upsample(X)
        X = self.relu(X)

        # Decoding Layer #1 to Decoding Layer #2
        X = self.convDecodeLayer2(X)
        X = self.relu(X)
        X = self.upsample(X)
        X = self.relu(X)

        # Decoding Layer #3 to Output Image
        X = self.convDecodeLayer3(X)
        X = self.relu(X)

        return X