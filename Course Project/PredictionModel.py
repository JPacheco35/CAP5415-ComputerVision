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

# Get the device to use (CPU/GPU(cuda))
if torch.cuda.is_available() == True:
    device = ("cuda")
else:
    device = "cpu"


""" Final Model to generate Boxes and Labels to classify images

The bounding boxes (locations) are predicted as encoded offsets w.r.t each of the 8732 prior (default) boxes.
See 'cxcy_to_gcxgcy' in utils.py for the encoding definition.

The class scores represent the scores of each object class in each of the 8732 bounding boxes located.
A high score for 'background' = no object.
"""
class PredictionModel(nn.Module):
    def __init__(self, numClasses):
        super(PredictionModel, self).__init__()

        self.numClasses = numClasses

        # Number of prior-boxes we are considering per position in each feature map
        numBoxes = {'lowFeatureMap1': 4,
                      'lowFeatureMap2': 6,
                      'highFeatureMap1': 6,
                      'highFeatureMap2': 6,
                      'highFeatureMap3': 4,
                      'highFeatureMap4': 4}
        # 4 prior-boxes implies we use 4 different aspect ratios, etc.

        # Localization prediction convolutions (predict offsets w.r.t prior-boxes)
        self.localLowFeatureMap1 = nn.Conv2d(in_channels=512, out_channels=numBoxes['lowFeatureMap1'] * 4, kernel_size=3, padding=1)
        self.localLowFeatureMap2 = nn.Conv2d(in_channels=1024, out_channels=numBoxes['lowFeatureMap2'] * 4, kernel_size=3, padding=1)
        self.localHighFeatureMap1 = nn.Conv2d(in_channels=512, out_channels=numBoxes['highFeatureMap1'] * 4, kernel_size=3, padding=1)
        self.localHighFeatureMap2 = nn.Conv2d(in_channels=256, out_channels=numBoxes['highFeatureMap2'] * 4, kernel_size=3, padding=1)
        self.localHighFeatureMap3 = nn.Conv2d(in_channels=256, out_channels=numBoxes['highFeatureMap3'] * 4, kernel_size=3, padding=1)
        self.localHighFeatureMap4 = nn.Conv2d(in_channels=256, out_channels=numBoxes['highFeatureMap4'] * 4, kernel_size=3, padding=1)

        # Class prediction convolutions (predict classes in localization boxes)
        self.classLowFeatureMap1 = nn.Conv2d(in_channels=512, out_channels=numBoxes['lowFeatureMap1'] * numClasses, kernel_size=3, padding=1)
        self.classLowFeatureMap2 = nn.Conv2d(in_channels=1024, out_channels=numBoxes['lowFeatureMap2'] * numClasses, kernel_size=3, padding=1)
        self.classHighFeatureMap1 = nn.Conv2d(in_channels=512, out_channels=numBoxes['highFeatureMap1'] * numClasses, kernel_size=3, padding=1)
        self.classHighFeatureMap2 = nn.Conv2d(in_channels=256, out_channels=numBoxes['highFeatureMap2'] * numClasses, kernel_size=3, padding=1)
        self.classHighFeatureMap3 = nn.Conv2d(in_channels=256, out_channels=numBoxes['highFeatureMap3'] * numClasses, kernel_size=3, padding=1)
        self.classHighFeatureMap4 = nn.Conv2d(in_channels=256, out_channels=numBoxes['highFeatureMap4'] * numClasses, kernel_size=3, padding=1)

        # Set Up Convolution Parameters
        for convLayer in self.children():
            # Actually check if the field is a 2d Convolution Layer
            if isinstance(convLayer, nn.Conv2d):
                # Initialize Weights and Biases
                nn.init.xavier_uniform_(convLayer.weight)
                nn.init.constant_(convLayer.bias, 0.)


    """ Forward Pass
    
    # All of the Feature Maps from previous models
    lowFeatureMap1: conv4_3 feature map
    lowFeatureMap2: conv7 feature map
    highFeatureMap1: conv8_2 feature map
    highFeatureMap2: conv9_2 feature map
    highFeatureMap3: conv10_2 feature map
    highFeatureMap4: conv11_2 feature map
    
    return: class scores and labels for each image in batch 
    """
    def forward(self, lowFeatureMap1, lowFeatureMap2, highFeatureMap1, highFeatureMap2, highFeatureMap3, highFeatureMap4):
        batchSize = lowFeatureMap1.size(0)

        # Predict Boxes
        locLowFeatureMap1 = self.localLowFeatureMap1(lowFeatureMap1)
        locLowFeatureMap1 = locLowFeatureMap1.permute(0, 2, 3,1).contiguous()
        locLowFeatureMap1 = locLowFeatureMap1.view(batchSize, -1, 4)

        locLowFeatureMap2 = self.localLowFeatureMap2(lowFeatureMap2)
        locLowFeatureMap2 = locLowFeatureMap2.permute(0, 2, 3, 1).contiguous()
        locLowFeatureMap2 = locLowFeatureMap2.view(batchSize, -1, 4)

        locHighFeatureMap1 = self.localHighFeatureMap1(highFeatureMap1)
        locHighFeatureMap1 = locHighFeatureMap1.permute(0, 2, 3, 1).contiguous()
        locHighFeatureMap1 = locHighFeatureMap1.view(batchSize, -1, 4)

        locHighFeatureMap2 = self.localHighFeatureMap2(highFeatureMap2)
        locHighFeatureMap2 = locHighFeatureMap2.permute(0, 2, 3, 1).contiguous()
        locHighFeatureMap2 = locHighFeatureMap2.view(batchSize, -1, 4)

        locHighFeatureMap3 = self.localHighFeatureMap3(highFeatureMap3)
        locHighFeatureMap3 = locHighFeatureMap3.permute(0, 2, 3, 1).contiguous()
        locHighFeatureMap3 = locHighFeatureMap3.view(batchSize, -1, 4)

        locHighFeatureMap4 = self.localHighFeatureMap4(highFeatureMap4)
        locHighFeatureMap4 = locHighFeatureMap4.permute(0, 2, 3, 1).contiguous()
        locHighFeatureMap4 = locHighFeatureMap4.view(batchSize, -1, 4)

        # Predict  Classes
        classLowFeatureMap1 = self.classLowFeatureMap1(lowFeatureMap1)
        classLowFeatureMap1 = classLowFeatureMap1.permute(0, 2, 3,1).contiguous()
        classLowFeatureMap1 = classLowFeatureMap1.view(batchSize, -1,self.numClasses)

        classLowFeatureMap2 = self.classLowFeatureMap2(lowFeatureMap2)
        classLowFeatureMap2 = classLowFeatureMap2.permute(0, 2, 3, 1).contiguous()
        classLowFeatureMap2 = classLowFeatureMap2.view(batchSize, -1,self.numClasses)

        classHighFeatureMap1 = self.classHighFeatureMap1(highFeatureMap1)
        classHighFeatureMap1 = classHighFeatureMap1.permute(0, 2, 3, 1).contiguous()
        classHighFeatureMap1 = classHighFeatureMap1.view(batchSize, -1, self.numClasses)

        classHighFeatureMap2 = self.classHighFeatureMap2(highFeatureMap2)
        classHighFeatureMap2 = classHighFeatureMap2.permute(0, 2, 3, 1).contiguous()
        classHighFeatureMap2 = classHighFeatureMap2.view(batchSize, -1, self.numClasses)

        classHighFeatureMap3 = self.classHighFeatureMap3(highFeatureMap3)
        classHighFeatureMap3 = classHighFeatureMap3.permute(0, 2, 3, 1).contiguous()
        classHighFeatureMap3 = classHighFeatureMap3.view(batchSize, -1, self.numClasses)

        classHighFeatureMap4 = self.classHighFeatureMap4(highFeatureMap4)
        classHighFeatureMap4 = classHighFeatureMap4.permute(0, 2, 3, 1).contiguous()
        classHighFeatureMap4 = classHighFeatureMap4.view(batchSize, -1, self.numClasses)

        # 8732 boxes
        # Concatenate in this specific order (i.e. must match the order of the prior-boxes)
        locations = torch.cat([locLowFeatureMap1, locLowFeatureMap2, locHighFeatureMap1, locHighFeatureMap2, locHighFeatureMap3, locHighFeatureMap4], dim=1)
        classScores = torch.cat([classLowFeatureMap1, classLowFeatureMap2, classHighFeatureMap1, classHighFeatureMap2, classHighFeatureMap3, classHighFeatureMap4], dim=1)

        # Return Prediction Results
        return locations, classScores