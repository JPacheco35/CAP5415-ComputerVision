# John Pacheco
# Course Project
# CAP 5415
# Fall 2023

# References:
# https://github.com/HaiNguyen2903/Single-Shot-Detector/blob/master/model.py
# https://medium.com/mlearning-ai/object-detection-explained-single-shot-multibox-detector-c45e6a7af40
# https://github.com/Jeffkang-94/pytorch-SSD300/blob/master/model.py
# https://pytorch.org/hub/nvidia_deeplearningexamples_ssd/

from utils import *
import torch.nn.functional as F

# Get the device to use (CPU/GPU(cuda))
if torch.cuda.is_available() == True:
    device = ("cuda")
else:
    device = "cpu"

# device = "cpu"
# print(device)

""" Secondary Model to get Higher Level Feature Maps """


class MiddleConvolutionModel(nn.Module):

    def __init__(self):
        super(MiddleConvolutionModel, self).__init__()

        # Extra Convolution Layers that will be applied after the pretrained VGG-16 Model

        # Note, While Separate Models, Numbering Pattern is continued to show the flow of layers
        self.conv8_1 = nn.Conv2d(in_channels=1024, out_channels=256, kernel_size=1, padding=0)
        self.conv8_2 = nn.Conv2d(in_channels=256, out_channels=512, kernel_size=3, stride=2, padding=1)

        self.conv9_1 = nn.Conv2d(in_channels=512, out_channels=128, kernel_size=1, padding=0)
        self.conv9_2 = nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, stride=2, padding=1)

        self.conv10_1 = nn.Conv2d(in_channels=256, out_channels=128, kernel_size=1, padding=0)
        self.conv10_2 = nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, padding=0)

        self.conv11_1 = nn.Conv2d(in_channels=256, out_channels=128, kernel_size=1, padding=0)
        self.conv11_2 = nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, padding=0)

        # Set Up Convolution Parameters
        for convLayer in self.children():
            # Actually check if the field is a 2d Convolution Layer
            if isinstance(convLayer, nn.Conv2d):
                # Initialize Weights and Biases
                nn.init.xavier_uniform_(convLayer.weight)
                nn.init.constant_(convLayer.bias, 0.)

    """
    Forward Pass

    :param X: The 19x19 Simpler Feature Map as a result of the pretrained VGG Model listed above
    :return: higher-level feature maps conv8_2, conv9_2, conv10_2, and conv11_2
    """

    def forward(self, X):

        # (N, 256, 19, 19)
        X = self.conv8_1(X)
        X = F.relu(X)

        # (N, 512, 10, 10)
        X = self.conv8_2(X)
        X = F.relu(X)

        # 1/4 of the more complex Feature Maps
        # (N, 512, 10, 10)
        highFeatureMap1 = X

        # (N, 128, 10, 10)
        X = self.conv9_1(X)
        X = F.relu(X)

        # (N, 256, 5, 5)
        X = self.conv9_2(X)
        X = F.relu(X)

        # 2/4 of the more complex Feature Maps
        # (N, 256, 5, 5)
        highFeatureMap2 = X

        # (N, 128, 5, 5)
        X = self.conv10_1(X)
        X = F.relu(X)

        # (N, 256, 3, 3)
        X = self.conv10_2(X)
        X = F.relu(X)

        # 3/4 of the more complex Feature Maps
        # (N, 256, 3, 3)
        highFeatureMap3 = X

        # (N, 128, 3, 3)
        X = self.conv11_1(X)
        X = F.relu(X)

        # (N, 256, 1, 1)
        X = self.conv11_2(X)
        X = F.relu(X)

        highFeatureMap4 = X

        # Return all the new feature maps
        return highFeatureMap1, highFeatureMap2, highFeatureMap3, highFeatureMap4

