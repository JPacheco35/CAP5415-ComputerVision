# John Pacheco
# Course Project
# CAP 5415
# Fall 2023

# References:
# https://github.com/HaiNguyen2903/Single-Shot-Detector/blob/master/model.py
# https://medium.com/mlearning-ai/object-detection-explained-single-shot-multibox-detector-c45e6a7af40
# https://github.com/Jeffkang-94/pytorch-SSD300/blob/master/model.py
# https://pytorch.org/hub/nvidia_deeplearningexamples_ssd/
# https://github.com/Zzh-tju/DIoU-SSD-pytorch/blob/master/utils/box/prior_box.py
# https://github.com/Zzh-tju/DIoU-SSD-pytorch/blob/master/utils/detection/detection.py

from utils import *
import torch.nn.functional as F
from math import sqrt
from PredictionModel import PredictionModel
from MiddleConvolutionsModel import MiddleConvolutionModel
from VGGBaseModel import VGGBaseModel

# Get the device to use (CPU/GPU(cuda))
if torch.cuda.is_available() == True:
    device = "cuda"
else:
    device = "cpu"

"""DEBUG: PRINT CURRENT DEVICE USED"""
# print(device)


"""
    Final Object Detection Model, Utilizes Single Shot Detection (SSD) Approach with 300x300 Tensors, Uses all 3 Models Together
"""
class ObjectDetectionModel(nn.Module):

    def __init__(self, numClasses):
        super(ObjectDetectionModel, self).__init__()

        self.numClasses = numClasses

        # Each of the 3 Models
        self.baseModel = VGGBaseModel()
        self.middleConvolutionModel = MiddleConvolutionModel()
        self.finalPredictionModel = PredictionModel(numClasses)

        # Since lowFeatureMap1 (conv4_3_feats) has a larger scale, it is rescaled
        self.rescaleFactors = nn.Parameter(torch.FloatTensor(1, 512, 1, 1))
        nn.init.constant_(self.rescaleFactors, val=20)

        # Prior boxes
        self.priorsCXCY = self.createDefaultBoxes()


    """ Forward Pass Function
    image: images, a batch of 300x300 tensors
    """
    def forward(self, X):

        # Run VGG base Model (lower level feature maps)
        lowFeatureMap1, lowFeatureMap2 = self.baseModel(X)

        # Rescale lowFeatureMap1 afterwards
        norm = lowFeatureMap1.pow(2).sum(dim=1, keepdim=True).sqrt()
        lowFeatureMap1 = lowFeatureMap1 / norm
        lowFeatureMap1 = lowFeatureMap1 * self.rescaleFactors

        # Run middleConvolutionLayers (higher level feature maps)
        highFeatureMap1, highFeatureMap2, highFeatureMap3, highFeatureMap4 = \
        self.middleConvolutionModel(lowFeatureMap2)

        # Run final Prediction Model (Which gives us the Predicted Boxes and Labels)
        predictedBoxes, predicetdClasses = self.finalPredictionModel(lowFeatureMap1, lowFeatureMap2, highFeatureMap1, highFeatureMap2,
                                                                                                     highFeatureMap3,highFeatureMap4)

        return predictedBoxes, predicetdClasses


    """ Creates default boxes for the SSD Model."""
    def createDefaultBoxes(self):

        fMapDimensions = {'conv4_3': 38,
                     'conv7': 19,
                     'conv8_2': 10,
                     'conv9_2': 5,
                     'conv10_2': 3,
                     'conv11_2': 1}

        objectScales = {'conv4_3': 0.1,
                      'conv7': 0.2,
                      'conv8_2': 0.375,
                      'conv9_2': 0.55,
                      'conv10_2': 0.725,
                      'conv11_2': 0.9}

        aspectRatios = {'conv4_3': [1., 2., 0.5],
                         'conv7': [1., 2., 3., 0.5, .333],
                         'conv8_2': [1., 2., 3., 0.5, .333],
                         'conv9_2': [1., 2., 3., 0.5, .333],
                         'conv10_2': [1., 2., 0.5],
                         'conv11_2': [1., 2., 0.5]}

        fMaps = list(fMapDimensions.keys())
        priorBoxes = []

        for k, fmap in enumerate(fMaps):

            for i in range(fMapDimensions[fmap]):

                for j in range(fMapDimensions[fmap]):

                    cx = (j + 0.5) / fMapDimensions[fmap]
                    cy = (i + 0.5) / fMapDimensions[fmap]

                    for ratio in aspectRatios[fmap]:

                        priorBoxes.append([cx, cy, objectScales[fmap] * sqrt(ratio), objectScales[fmap] / sqrt(ratio)])

                        # Case: Ratio is 1
                        if ratio == 1.:
                            try:
                                additional_scale = sqrt(objectScales[fmap] * objectScales[fMaps[k + 1]])

                            # Special Case: Last Feature Map
                            except IndexError:
                                additional_scale = 1.
                            priorBoxes.append([cx, cy, additional_scale, additional_scale])

        # priorBoxes = torch.FloatTensor(priorBoxes).to(device)
        return torch.FloatTensor(priorBoxes).to(device)


    """ Run Object Detection for all images in a Batch, return final predictions
        predictedBoxes: predicted locations/boxes
        predictedScores: class scores for each of the encoded boxes
        minScore: min threshold for a box to be considered a match to a class
        maxOverlap: max IoU value to avoid NMS
        k: keep top 2 closest matches
    """
    def objectDetection(self, predictedBoxes, predictedScores, minScore, maxOverlap, k):

        batchSize = predictedBoxes.size(0)
        numPriorBoxes = self.priorsCXCY.size(0)
        predictedScores = F.softmax(predictedScores, dim=2)

        # Lists to store final predicted boxes, labels, and scores for all images
        allImageBoxes = list()
        allImageLabels = list()
        allImageScores = list()

        assert numPriorBoxes == predictedBoxes.size(1) == predictedScores.size(1)

        for i in range(batchSize):

            # Decode object coordinates from the form we regressed predicted boxes to
            decodedLocations = cxcy_to_xy(
                gcxgcyTocxcy(predictedBoxes[i], self.priorsCXCY))  # (8732, 4), these are fractional pt. coordinates

            # Lists to store boxes and scores for this image
            imageBoxes = list()
            imageLabels = list()
            imageScores = list()

            # Check for each class
            for Class in range(1, self.numClasses):

                # Keep Boxes and Scores above threshold
                classScores = predictedScores[i][:, Class]
                scoreAboveMinScore = classScores > minScore
                numAboveMinScore = scoreAboveMinScore.sum().item()

                # Skip if no scores meet the threshold
                if numAboveMinScore == 0:
                    continue

                classScores = classScores[scoreAboveMinScore]
                classDecodedLocations = decodedLocations[scoreAboveMinScore]

                # Sort predicted boxes and scores by scores
                classScores, sort_ind = classScores.sort(dim=0, descending=True)  # (n_qualified), (n_min_score)
                classDecodedLocations = classDecodedLocations[sort_ind]  # (n_min_score, 4)

                # Find the overlap between predicted boxes
                overlap = intersectionOverUnion(classDecodedLocations, classDecodedLocations)  # (n_qualified, n_min_score)

                # Non-Maximum Suppression (NMS)

                # keep track of which predicted boxes to suppress 1 suppress, 0 don't suppress
                doSuppress = torch.zeros((numAboveMinScore), dtype=torch.uint8).to(device)

                # Consider each box in order of decreasing scores
                for box in range(classDecodedLocations.size(0)):

                    # If this box is already marked for suppression
                    if doSuppress[box] == 1:
                        continue

                    # Suppress boxes whose overlaps (with this box) are greater than maximum overlap
                    # Find such boxes and update suppress indices
                    doSuppress = torch.max(doSuppress, overlap[box] > maxOverlap)

                    # Don't suppress this box, even though it has an overlap of 1 with itself
                    doSuppress[box] = 0

                # Store only unsuppressed boxes for this class
                imageBoxes.append(classDecodedLocations[1 - doSuppress])
                imageLabels.append(torch.LongTensor((1 - doSuppress).sum().item() * [Class]).to(device))
                imageScores.append(classScores[1 - doSuppress])

            # Special case: No Boxes Detected
            if len(imageBoxes) == 0:
                imageBoxes.append(torch.FloatTensor([[0., 0., 1., 1.]]).to(device))
                imageLabels.append(torch.LongTensor([0]).to(device))
                imageScores.append(torch.FloatTensor([0.]).to(device))

            # Merge all the Tensors
            imageBoxes = torch.cat(imageBoxes, dim=0)
            imageLabels = torch.cat(imageLabels, dim=0)
            imageScores = torch.cat(imageScores, dim=0)
            numObjects = imageScores.size(0)

            # Keep to K object detections
            if numObjects > k:
                imageScores, sort_ind = imageScores.sort(dim=0, descending=True)
                imageScores = imageScores[:k]
                imageBoxes = imageBoxes[sort_ind][:k]
                imageLabels = imageLabels[sort_ind][:k]

            # Append to lists that store predicted boxes and scores for all images
            allImageBoxes.append(imageBoxes)
            allImageLabels.append(imageLabels)
            allImageScores.append(imageScores)

        # Return Final Detections of Boxes, Labels, and Scores for all images in the batch
        return allImageBoxes, allImageLabels, allImageScores