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
import torchvision

# Get the device to use (CPU/GPU(cuda))
if torch.cuda.is_available() == True:
    device = ("cuda")
else:
    device = "cpu"

# device = "cpu"
# print(device)

""" VGG base convolutions to produce lower-level feature maps. """
class VGGBaseModel(nn.Module):

    # Initialize Class
    def __init__(self):
        super(VGGBaseModel, self).__init__()

        # Regular layers in VGG16
        self.conv1_1 = nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3, padding=1)
        self.conv1_2 = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv2_1 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        self.conv2_2 = nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv3_1 = nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, padding=1)
        self.conv3_2 = nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, padding=1)
        self.conv3_3 = nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3, padding=1)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2, ceil_mode=True)

        self.conv4_1 = nn.Conv2d(in_channels=256, out_channels=512, kernel_size=3, padding=1)
        self.conv4_2 = nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1)
        self.conv4_3 = nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv5_1 = nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1)
        self.conv5_2 = nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1)
        self.conv5_3 = nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1)
        self.pool5 = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)

        # Replace the Final 2 FCL Layers with Convolutional Layers
        self.conv6 = nn.Conv2d(in_channels=512, out_channels=1024, kernel_size=3, padding=6, dilation=6)
        self.conv7 = nn.Conv2d(in_channels=1024, out_channels=1024, kernel_size=1)

        # Load the pretrained layers
        self.loadVGGLayers()


    """
    Forward Pass

    :param image: images, a tensor of dimensions (N, 3, 300, 300)
    :return: lower-level feature maps conv4_3 and conv7
    """
    def forward(self, X):

        # (N, 64, 300, 300)
        X = self.conv1_1(X)
        X = F.relu(X)

        # (N, 64, 300, 300)
        X = self.conv1_2(X)
        X = F.relu(X)

        # (N, 64, 150, 150)
        X = self.pool1(X)


        # (N, 128, 150, 150)
        X = self.conv2_1(X)
        X = F.relu(X)

        # (N, 128, 150, 150)
        X = self.conv2_2(X)
        X = F.relu(X)

        # (N, 128, 75, 75)
        X = self.pool2(X)


        # (N, 256, 75, 75)
        X = self.conv3_1(X)
        X = F.relu(X)

        # (N, 256, 75, 75)
        X = self.conv3_2(X)
        X = F.relu(X)

        # (N, 256, 75, 75)
        X = self.conv3_3(X)
        X = F.relu(X)

        # (N, 256, 38, 38)
        X = self.pool3(X)


        # (N, 512, 38, 38)
        X = self.conv4_1(X)
        X = F.relu(X)

        # (N, 512, 38, 38)
        X = self.conv4_2(X)
        X = F.relu(X)

        # (N, 512, 38, 38)
        X = self.conv4_3(X)
        X = F.relu(X)


        # 38x38 Feature Map
        lowFeatureMap1 = X

        X = self.pool4(X)  # (N, 512, 19, 19)


        # (N, 512, 19, 19)
        X = self.conv5_1(X)
        X = F.relu(X)

        # (N, 512, 19, 19)
        X = self.conv5_2(X)
        X = F.relu(X)

        # (N, 512, 19, 19)
        X = self.conv5_3(X)
        X = F.relu(X)

        # (N, 512, 19, 19)
        X = self.pool5(X)

        # (N, 1024, 19, 19)
        X = self.conv6(X)
        X = F.relu(X)

        # (N, 1024, 19, 19)
        X = self.conv7(X)
        X = F.relu(X)

        # 19x19 Feature Map
        lowFeatureMap2 = X

        # Return Feature Maps for the Next Model
        return lowFeatureMap1, lowFeatureMap2

    """
    A VGG-16 Model pretrained on ImageNet task is used as the base.
    Documentation for it is here --> https://pytorch.org/docs/stable/torchvision/models.html#torchvision.models.vgg16
    Load in the Pre-Trained Model into the VGG Model defined above (its the same)
    """
    def loadVGGLayers(self):

        # Current state of model
        stateDictionary = self.state_dict()
        parameters = list(stateDictionary.keys())

        # Get and Load the Pretrained Model
        pretrainedStateDict = torchvision.models.vgg16(pretrained=True).state_dict()
        pretrainedParams = list(pretrainedStateDict.keys())

        # Copy over Pretrained Params to this model (skip the final 2 FCL Layers)
        for i, param in enumerate(parameters[:-4]):
            stateDictionary[param] = pretrainedStateDict[pretrainedParams[i]]


        # Convert Final 2 Fully Connected Layers of VGG into Convolutional Ones

        # Grab Pre-Trained Weights and Biases
        convFC6weights = pretrainedStateDict['classifier.0.weight'].view(4096, 512, 7, 7)
        conFC7bias = pretrainedStateDict['classifier.0.bias']

        # Convert Pre-Trained Parameters for Convolutional Use
        stateDictionary['conv6.weight'] = downsampleTensor(convFC6weights, m=[4, None, 3, 3])
        stateDictionary['conv6.bias'] = downsampleTensor(conFC7bias, m=[4])


        # Grab Pre-Trained Weights and Biases
        convFC7weights = pretrainedStateDict['classifier.3.weight'].view(4096, 4096, 1, 1)
        convFC7bias = pretrainedStateDict['classifier.3.bias']

        # Convert Pre-Trained Parameters for Convolutional Use
        stateDictionary['conv7.weight'] = downsampleTensor(convFC7weights, m=[4, 4, None, None])
        stateDictionary['conv7.bias'] = downsampleTensor(convFC7bias, m=[4])

        # Update the model's state with new Weights and Biases
        self.load_state_dict(stateDictionary)

        '''DEBUG: PRINT WHEN SUCCESSFUL'''
        # print("\nLoaded pretrained base model.\n")