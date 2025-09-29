# John Pacheco
# Course Project
# CAP 5415
# Fall 2023

# References:
# https://github.com/MendelXu/ANN/blob/master/utils/tools/average_meter.py
# https://github.com/amdegroot/ssd.pytorch/blob/master/utils/augmentations.py
# https://github.com/Zzh-tju/DIoU-SSD-pytorch/blob/master/utils/box/box_utils.py
# https://github.com/PhanHuyThong/Pytorch_object_detection_MNIST/blob/master/utils.py
# https://github.com/Zzh-tju/DIoU-SSD-pytorch/blob/master/utils/box/prior_box.py
# https://github.com/biyoml/PyTorch-SSD/blob/master/utils/misc.py
# https://github.com/amdegroot/ssd.pytorch/blob/master/utils/augmentations.py
# https://pytorch.org/vision/master/generated/torchvision.transforms.v2.RandomPhotometricDistort.html
# https://pytorch.org/docs/stable/torchvision/models.html


import json
import os
import torch
import random
import xml.etree.ElementTree as ET
import torchvision.transforms.functional as FT
from torch import nn

# Get the device to use (CPU/GPU(cuda))
if torch.cuda.is_available() == True:
    device = ("cuda")
else:
    device = "cpu"


# The 20 Classes of Objects that we are detecting for in the VOC Dataset
labels = ('aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat', 'chair', 'cow', 'dining table',
          'dog', 'horse', 'motorbike', 'person', 'potted plant', 'sheep', 'sofa', 'train', 'tv/monitor')

# Label Mapping to number to class name ie. 0:Class
labelMap = {k: v + 1 for v, k in enumerate(labels)}
labelMap['background'] = 0
reverseLabelMap = {v: k for k, v in labelMap.items()}


# 20 Colors used for drawing the boxes
boxColors = ['#ff0000', '#00ff00', '#0000ff', '#ffff00', '#ff00ff', '#00ffff', '#800080', '#ffa500',
                   '#008000', '#800000', '#000080', '#808000', '#008080', '#ffc0cb', '#ffd700', '#a52a2a', '#ff6347',
                   '#4b0082', '#00ff7f', '#8a2be2', '#ffffff']


# Map each color to a single class
labelColorMap = {k: boxColors[i] for i, k in enumerate(labelMap.keys())}


''' Reads an Annotation File and returns the Classes, Boxes, and Difficulty'''
''' annotationPath -- The path of the JSON file for the annotation'''
def parseAnnotation(annotationPath):

    rootPath = ET.parse(annotationPath).getroot()

    # Set up lists for output values
    boxes = list()
    classes = list()
    difficulties = list()

    # Check Every Item in Object
    for object in rootPath.iter('object'):

        # Parse Difficulty
        difficult = int(object.find('difficult').text == '1')

        # Parse Class Labels
        label = object.find('name').text.lower().strip()
        if label not in labelMap:
            continue

        # Parse Bounding Boxes
        bbox = object.find('bndbox')

        # Parse Coordinated inside the Boxes
        xmin = int(bbox.find('xmin').text) - 1
        ymin = int(bbox.find('ymin').text) - 1
        xmax = int(bbox.find('xmax').text) - 1
        ymax = int(bbox.find('ymax').text) - 1

        # Add all Parsed Values to respective Lists
        boxes.append([xmin, ymin, xmax, ymax])
        classes.append(labelMap[label])
        difficulties.append(difficult)

    # Return Parsed JSON Data
    return {'boxes': boxes, 'labels': classes, 'difficulties': difficulties}



""" Parse VOC Datasets and create JSON files with Box,Class Labels, and Difficulty Data
    voc7: path to the VOC2007
    voc12: path to the VOC 2012
    outputFolder: Output Folder for JSON Files
"""
def createDataSheets(voc7, voc12, outputFolder):

    # Get Absolute Paths for Both Datasets
    voc7 = os.path.abspath(voc7)
    voc12 = os.path.abspath(voc12)

    trainImages = list()
    trainObjects = list()

    # Total Sum of All Objects across All Images
    numObjects = 0

    # Get Training Data from BOTH Datasets
    for path in [voc7, voc12]:

        # Get All Image Ids for Training Data
        with open(os.path.join(path, 'ImageSets/Main/trainval.txt')) as f:
            ids = f.read().splitlines()

        # Parse Annotation Data for each Image Id
        for id in ids:

            objects = parseAnnotation(os.path.join(path, 'Annotations', id + '.xml'))

            # No Boxes, then skip
            if len(objects['boxes']) == 0:
                continue

            # Add Objects to Sum
            numObjects += len(objects)
            trainObjects.append(objects)
            trainImages.append(os.path.join(path, 'JPEGImages', id + '.jpg'))

    # Make sure nothing was skipped/missing
    assert len(trainObjects) == len(trainImages)

    # Save JSON Files

    # Save Training Images
    with open(os.path.join(outputFolder, 'trainImages.json'), 'w') as j:
        json.dump(trainImages, j)

    # Save Training Annotations
    with open(os.path.join(outputFolder, 'trainAnnotations.json'), 'w') as j:
        json.dump(trainObjects, j)

    # Save Labels (The 20 Classes + Background Class Mapped to Numbers 1-21)
    with open(os.path.join(outputFolder, 'labels.json'), 'w') as j:
        json.dump(labelMap, j)  # save label map too

    '''DEBUG: PRINT RESULTS OF SAVING TRAINING DATA'''
    # print('\nThere are %d training images containing a total of %d objects. Files have been saved to %s.' % (len(trainImages), numObjects, os.path.abspath(outputFolder)))



    # Now do the same for Testing Data
    testingImages = list()
    testingObjects = list()
    numObjects = 0

    # Find IDs of images in the test data
    with open(os.path.join(voc7, 'ImageSets/Main/test.txt')) as f:
        ids = f.read().splitlines()


    # Parse Annotation Data for each Image Id
    for id in ids:
        objects = parseAnnotation(os.path.join(voc7, 'Annotations', id + '.xml'))

        # No Boxes, then skip
        if len(objects) == 0:
            continue

        # Add Objects to Sum
        testingObjects.append(objects)
        numObjects += len(objects)
        testingImages.append(os.path.join(voc7, 'JPEGImages', id + '.jpg'))

    # Make sure nothing was skipped/missing
    assert len(testingObjects) == len(testingImages)

    # Save JSON Files

    # Save Testing Images
    with open(os.path.join(outputFolder, 'testImages.json'), 'w') as j:
        json.dump(testingImages, j)

    # Save Training Annotations
    with open(os.path.join(outputFolder, 'testAnnotations.json'), 'w') as j:
        json.dump(testingObjects, j)

    '''DEBUG: PRINT RESULTS OF SAVING TESTING DATA'''
    print('\nThere are %d test images containing a total of %d objects. Files have been saved to %s.' % (
        len(testingImages), numObjects, os.path.abspath(outputFolder)))



""" Down-sample tensor by, keep on every m values
    tensor: tesnor to downsample
    m: list downsample factor for each tensor dimension
"""
def downsampleTensor(tensor, m):

    # Make sure there is a downsample scale for each dimension in the tensor
    assert tensor.dim() == len(m)

    # Keep every mth value for each dimension
    for d in range(tensor.dim()):
        if m[d] is not None:
            tensor = tensor.index_select(dim=d,index=torch.arange(start=0, end=tensor.size(d), step=m[d]).long())

    # Return new tensor
    return tensor



""" Calculate the Mean Average Precision (mAP) of image detections
    detectedBoxes: Detected Boxes
    detectedLabels: Detected Class Labels
    detectedScores: Detected Class Scores
    trueBoxes: Ground Truth Boxes
    trueLabels: Ground Truth Class Labels
    trueDifficulties: Ground Truth Difficulties
"""
def calculateMeanAveragePrecision(detectedBoxes, detectedLabels, detectedScores, trueBoxes, trueLabels, trueDifficulties):

    # Make sure each batch image as its boxes, labels, and scores
    assert len(detectedBoxes) == len(detectedLabels) == len(detectedScores) == len(trueBoxes) == len(trueLabels) == len(trueDifficulties)

    # Get Number of Image Classes
    numClasses = len(labelMap)

    # Store Ground Truths for each image in the batch
    trueImages = list()
    for i in range(len(trueLabels)):
        trueImages.extend([i] * trueLabels[i].size(0))

    trueImages = torch.LongTensor(trueImages).to(device)
    trueBoxes = torch.cat(trueBoxes, dim=0)
    trueLabels = torch.cat(trueLabels, dim=0)
    trueDifficulties = torch.cat(trueDifficulties, dim=0)

    # Make sure each ground truth image has its boxes and labels
    assert trueImages.size(0) == trueBoxes.size(0) == trueLabels.size(0)

    # Store all detections for each image in the batch
    imageDetections = list()
    for i in range(len(detectedLabels)):
        imageDetections.extend([i] * detectedLabels[i].size(0))

    imageDetections = torch.LongTensor(imageDetections).to(device)
    detectedBoxes = torch.cat(detectedBoxes, dim=0)
    detectedLabels = torch.cat(detectedLabels, dim=0)
    detectedScores = torch.cat(detectedScores, dim=0)

    # Make sure each batch image has its labels, scores, and boxes
    assert imageDetections.size(0) == detectedBoxes.size(0) == detectedLabels.size(0) == detectedScores.size(0)

    # Calculate APs for each class (except the background class (which is nothing))
    averagePrecisions = torch.zeros((numClasses - 1), dtype=torch.float)

    # Run for each class
    for c in range(1, numClasses):

        # Only use ground truths of this class (c)
        trueClassImages = trueImages[trueLabels == c]
        trueClassBoxes = trueBoxes[trueLabels == c]
        trueClassDifficulties = trueDifficulties[trueLabels == c]
        numEasyClassObjects = (1 - trueClassDifficulties).sum().item()

        # Keep track of which ground truths we've detected
        trueClassBoxesDetected = torch.zeros((trueClassDifficulties.size(0)), dtype=torch.uint8).to(device)

        # Use detections with this class (c)
        detectedClassImages = imageDetections[detectedLabels == c]
        detectedClassBoxes = detectedBoxes[detectedLabels == c]
        detectedClassScores = detectedScores[detectedLabels == c]

        numClassDetections = detectedClassBoxes.size(0)

        # Skip the rest if there are Zero detections of a class in this batch
        if numClassDetections == 0:
            continue

        # Sort detections by scores (Highest --> Lowest)
        detectedClassScores, sortIndices = torch.sort(detectedClassScores, dim=0, descending=True)
        detectedClassImages = detectedClassImages[sortIndices]
        detectedClassBoxes = detectedClassBoxes[sortIndices]


        # Store True Positives and False Positives
        truePositives = torch.zeros((numClassDetections), dtype=torch.float).to(device)
        flasePositives = torch.zeros((numClassDetections), dtype=torch.float).to(device)

        # Run through each class detection
        for detection in range(numClassDetections):

            thisDetectionBox = detectedClassBoxes[detection].unsqueeze(0)
            thisImage = detectedClassImages[detection]

            # Find objects in the image with this class
            objectBoxes = trueClassBoxes[trueClassImages == thisImage]
            objectDifficulties = trueClassDifficulties[trueClassImages == thisImage]

            # Case: No instance of Class
            if objectBoxes.size(0) == 0:
                flasePositives[detection] = 1
                continue

            # The the IoU between detection and ground truths
            overlaps = intersectionOverUnion(thisDetectionBox, objectBoxes)
            maxOverlap, ind = torch.max(overlaps.squeeze(0), dim=0)

            # ind is index of object in the image tensors objectBoxes and objectDifficulties
            temp = range(trueClassBoxes.size(0))
            index = trueClassImages == thisImage
            index2 = ind

            # print("temp = " + str(temp))
            # print("index = " + str(index))
            # print("index2 = " + str(index2))

            # originalIndex = torch.rand(2,2)
            # originalIndex.to(device)
            # originalIndex = torch.LongTensor(temp)[index][index2].to(device)

            originalIndex = torch.LongTensor(temp)
            originalIndex = originalIndex.to(device)
            originalIndex = originalIndex[index][index2]

            # We need 'original_ind' to update 'true_class_boxes_detected'

            # If the maximum overlap is greater than the threshold of 0.5, it's a match
            # print("HereA")

            if maxOverlap.item() > 0.5:

                # If the object is difficult, ignore it
                if objectDifficulties[ind] == 0:

                    # new detection --> True Postive
                    if trueClassBoxesDetected[originalIndex] == 0:
                        truePositives[detection] = 1
                        trueClassBoxesDetected[originalIndex] = 1  # this object has now been detected/accounted for

                    # Otherwise, False Positive
                    else:
                        flasePositives[detection] = 1

            # False Positive
            else:
                flasePositives[detection] = 1

        # print("HereB")

        # Compute total precision and recall at each detection in the order of decreasing scores
        totalTruePositives = torch.cumsum(truePositives, dim=0)

        # print("HereC")
        totalFalsePositives = torch.cumsum(flasePositives, dim=0)

        # print("HereD")
        totalPrecision = totalTruePositives / (totalTruePositives + totalFalsePositives + 1e-10)

        # print("HereE")
        totalRecall = totalTruePositives / numEasyClassObjects

        # Find the mean of the maximum of the precisions corresponding to recalls above the threshold 't'
        # print("HereF")
        recallThresholds = torch.arange(start=0, end=1.1, step=.1).tolist()

        # print("HereG")
        precisions = torch.zeros((len(recallThresholds)), dtype=torch.float).to(device)
        for i, t in enumerate(recallThresholds):
            print(i)
            recallsAboveThreshold = totalRecall >= t
            if recallsAboveThreshold.any():
                precisions[i] = totalPrecision[recallsAboveThreshold].max()
            else:
                precisions[i] = 0.

        # print("HereI")
        averagePrecisions[c - 1] = precisions.mean()

    # Calculate Mean Average Precision (mAP)

    # print("HereJ")

    # get mAP and AP for each class
    meanAveragePrecision = averagePrecisions.mean().item()
    averagePrecisions = {reverseLabelMap[c + 1]: v for c, v in enumerate(averagePrecisions.tolist())}

    return averagePrecisions, meanAveragePrecision



""" Convert bounding boxes from boundary coordinates (x_min, y_min, x_max, y_max) to center-size coordinates (c_x, c_y, w, h).
     xy: bounding boxes in xy coordinates (pixels 
"""
def xy_to_cxcy(xy):
    return torch.cat([(xy[:, 2:] + xy[:, :2]) / 2, xy[:, 2:] - xy[:, :2]], dim=1)


""" Convert bounding boxes from center-size coordinates to boundary coordinates (xy).
    cxcy: bounding boxes in center-size coordinates
"""
def cxcy_to_xy(cxcy):
    return torch.cat([cxcy[:, :2] - (cxcy[:, 2:] / 2),cxcy[:, :2] + (cxcy[:, 2:] / 2)], dim=1)


""" encode center-size bounding boxes with respect to the corresponding prior boxes. Returns Encoded Bounding Boxes
    cxcy: bounding boxes in center-size coordinates
    priorsCXCY: prior boxes to encode with
"""
def cxcy_to_gcxgcy(cxcy, priorsCXCY):
    return torch.cat([(cxcy[:, :2] - priorsCXCY[:, :2]) / (priorsCXCY[:, 2:] / 10), torch.log(cxcy[:, 2:] / priorsCXCY[:, 2:]) * 5], dim=1)


""" decode bounding box coordinates predicted by the model, return bounding boxes in center-size form
gcxgcy: encoded bounding boxes, output of model
priorsCXCY: prior boxes with respect to which the encoding is done with
"""
def gcxgcyTocxcy(gcxgcy, priorsCXCY):


    return torch.cat([gcxgcy[:, :2] * priorsCXCY[:, 2:] / 10 + priorsCXCY[:, :2], torch.exp(gcxgcy[:, 2:] / 5) * priorsCXCY[:, 2:]], dim=1)



""" Calculates Intersection over Union (IoU) of every box combination between two sets of boxes that are in boundary coordinates.
    box1: set 1, a tensor of dimensions (n1, 4)
    box2: set 2, a tensor of dimensions (n2, 4)
"""
def intersectionOverUnion(box1, box2):

    # Calculate Upper and Lower Bounds
    lowerBounds = torch.max(box1[:, :2].unsqueeze(1), box2[:, :2].unsqueeze(0))
    upperBounds = torch.min(box1[:, 2:].unsqueeze(1), box2[:, 2:].unsqueeze(0))
    dimensions = torch.clamp(upperBounds - lowerBounds, min=0)

    # Calculate the Intersection of the 2 Bounding Boxes
    intersection = dimensions[:, :, 0] * dimensions[:, :, 1]

    # Get Area of each bounding box
    box1Area = (box1[:, 2] - box1[:, 0]) * (box1[:, 3] - box1[:, 1])
    box2Area = (box2[:, 2] - box2[:, 0]) * (box2[:, 3] - box2[:, 1])

    # Get Union of both bounding boxes
    union = box1Area.unsqueeze(1) + box2Area.unsqueeze(0) - intersection

    # Return Intersection Divided by  Union
    return intersection / union


""" Perform zooming out by placing image on large blank image, return larger image with update boxes 
image: the image
boxes: bounding boxes in xy coordinates
filler: RBG values of the filler space
"""
def expandImage(image, boxes, filler):

    # Get oringal image size
    originalHeight = image.size(1)
    originalWidth = image.size(2)

    # Scale the image by a random factor,1x 2x 3x or 4x
    scale = random.uniform(a=1, b=4)

    # Get new dimensions of image
    newHeight = int(scale * originalHeight)
    newWidth = int(scale * originalWidth)

    # Create new image with filler
    filler = torch.FloatTensor(filler)
    newImage = torch.ones((3, newHeight, newWidth), dtype=torch.float) * filler.unsqueeze(1).unsqueeze(1)

    # Place the original image at random coordinates on the new image
    left = random.randint(0, newWidth - originalWidth)
    right = left + originalWidth
    top = random.randint(0, newHeight - originalHeight)
    bottom = top + originalHeight
    newImage[:, top:bottom, left:right] = image

    # Update Bounding Boxes coordinates
    newBoxes = boxes + torch.FloatTensor([left, top, left, top]).unsqueeze(0)

    # Return New Images and new Boxes
    return newImage, newBoxes



""" Performs a random crop on the image, for training purposes
image: the image, a tensor of dimensions 
boxes: bounding boxes in boundary coordinates, a tensor of dimensions
labels: labels of objects, a tensor of dimensions 
difficulties: difficulties of detection of these objects, a tensor of dimensions 
"""
def randomCropImage(image, boxes, labels, difficulties):

    # Get the Original Image Size
    originalHeight = image.size(1)
    originalWidth = image.size(2)

    # Keep picking a random minimum overlap until a complete crop is made
    while True:
        # pick random value
        minimumOverlap = random.choice([0., .1, .3, .5, .7, .9, None])

        # Case: No Cropping, return function input values
        if minimumOverlap is None:
            return image, boxes, labels, difficulties

        # Try at most 50 times
        maxTrials = 50
        for _ in range(maxTrials):

            minimumScale = 0.3

            scaleHeight = random.uniform(minimumScale, 1)
            scaleWidth = random.uniform(minimumScale, 1)

            newHeight = int(scaleHeight * originalHeight)
            newWidth = int(scaleWidth * originalWidth)

            # Aspect ratio has to between 1/2 to 2
            aspectRatio = newHeight / newWidth
            if not 0.5 < aspectRatio < 2:
                continue

            # Crop coordinates
            left = random.randint(0, originalWidth - newWidth)
            right = left + newWidth

            top = random.randint(0, originalHeight - newHeight)
            bottom = top + newHeight

            crop = torch.FloatTensor([left, top, right, bottom])

            # Get IoU between cropped image and original bounding boxes
            overlap = intersectionOverUnion(crop.unsqueeze(0),boxes)
            overlap = overlap.squeeze(0)

            # No IoU is above threshold, try another crop (too much)
            if overlap.max().item() < minimumOverlap:
                continue

            # Crop image
            newImage = image[:, top:bottom, left:right]

            # Find centers of original bounding boxes
            boundingBoxCenters = (boxes[:, :2] + boxes[:, 2:]) / 2.

            # Find bounding boxes whose centers are in the crop
            centersInCrop = (boundingBoxCenters[:, 0] > left) * (boundingBoxCenters[:, 0] < right) * (boundingBoxCenters[:, 1] > top) * (boundingBoxCenters[:, 1] < bottom)

            # No bounding Boxes are centered in the crop, try another crop
            if not centersInCrop.any():
                continue

            # Discard bounding boxes that don't meet this criterion
            newBoxes = boxes[centersInCrop,:]
            newLabels = labels[centersInCrop]
            newDifficulties = difficulties[centersInCrop]

            # Update new Bounding Boxes
            newBoxes[:, :2] = torch.max(newBoxes[:, :2], crop[:2])
            newBoxes[:, :2] -= crop[:2]
            newBoxes[:, 2:] = torch.min(newBoxes[:, 2:], crop[2:])
            newBoxes[:, 2:] -= crop[:2]

            # Return new Images and Annotation Data
            return newImage, newBoxes, newLabels, newDifficulties



""" Flip image horizontally. Used for training
image: image, the Image
boxes: bounding boxes of the image
"""
def flipImageHorizontally(image, boxes):

    # Flip the image
    newImages = FT.hflip(image)

    # Flip the bounding boxes
    newBoxes = boxes
    newBoxes[:, 0] = image.width - boxes[:, 0] - 1
    newBoxes[:, 2] = image.width - boxes[:, 2] - 1
    newBoxes = newBoxes[:, [2, 1, 0, 3]]

    return newImages, newBoxes



""" Resize an image to (300, 300), This is what the model in the paper uses
image: the Image
boxes: bounding boxes of the image
"""
def resizeImage(image, boxes, dims=(300, 300), returnPercentCoordinates=True):

    # Resize image
    newImage = FT.resize(image, dims)

    # Resize bounding boxes
    oldDimensions = torch.FloatTensor([image.width, image.height, image.width, image.height]).unsqueeze(0)
    newBoxes = boxes / oldDimensions

    # If True, Bounding Box Coordinates are percetnage of the total image width and height
    if not returnPercentCoordinates:
        new_dims = torch.FloatTensor([dims[1], dims[0], dims[1], dims[0]]).unsqueeze(0)
        newBoxes = newBoxes * new_dims

    return newImage, newBoxes



"""
Distort brightness, contrast, saturation, and hue, each with a 50% chance, in random order. Return new image
image: image, a PIL Image
"""
def photometricDistortImage(image):
    newImage = image

    # The 5 possible distortions
    distortions = [FT.adjust_brightness,FT.adjust_contrast,FT.adjust_saturation,FT.adjust_hue]
    random.shuffle(distortions)

    # Go through each of the 5 distortions, 50% chance for each one to apply
    for d in distortions:
        if random.random() < 0.5:

            if d.__name__ is 'adjust_hue':
                adjustFactor = random.uniform(-18 / 255., 18 / 255.)
            else:
                adjustFactor = random.uniform(0.5, 1.5)

            # Apply distortion
            newImage = d(newImage, adjustFactor)

    return newImage



""" Apply the transformations above.
image: an image
boxes: bounding boxes in xy coords
labels: object labels
difficulties: difficulties of objects
split: either 'TRAIN' or 'TEST'
"""
def transformImage(image, boxes, labels, difficulties, split):
    assert split in {'TRAIN', 'TEST'}

    # Mean and standard deviation of ImageNet data that our base VGG from torchvision
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    newImage = image
    newBoxes = boxes
    newLabels = labels
    newDifficulties = difficulties

    # Transformations for Training Data
    if split == 'TRAIN':

        # Apply photometric distortions (randomly)
        newImage = photometricDistortImage(newImage)

        # convert to a tensor
        newImage = FT.to_tensor(newImage)

        # Expand image -- 50% chance
        if random.random() < 0.5:
            newImage, newBoxes = expandImage(newImage, boxes, filler=mean)

        # Randomly crop image
        newImage, newBoxes, newLabels, newDifficulties = randomCropImage(newImage, newBoxes, newLabels,
                                                                             newDifficulties)

        # Convert back to an image
        newImage = FT.to_pil_image(newImage)

        # Flip image -- 50% chance
        if random.random() < 0.5:
            newImage, newBoxes = flipImageHorizontally(newImage, newBoxes)

    # Resize image to 300x300
    newImage, newBoxes = resizeImage(newImage, newBoxes, dims=(300, 300))

    # Convert to tensor again
    newImage = FT.to_tensor(newImage)

    # Normalize image by mean and stddev listed earlier
    newImage = FT.normalize(newImage, mean=mean, std=std)

    return newImage, newBoxes, newLabels, newDifficulties



""" Top-k accuracy, from predicted and true labels.
scores: scores from the model
targets: true labels
k: k in top-k accuracy
"""
def topKAccuracy(scores, targets, k):
    batchSize = targets.size(0)
    _, index = scores.topk(k, 1, True, True)
    correct = index.eq(targets.view(-1, 1).expand_as(index))
    totalCorrect = correct.view(-1).float().sum()
    return totalCorrect.item() * (100.0 / batchSize)



""" Keeps track of most recent, average, sum, and count of a metric. """
class AverageMeter(object):
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count



"""
The MultiBox loss, a loss function for object detection.

This is a combination of:
(1) a localization loss for the predicted locations of the boxes, and
(2) a confidence loss for the predicted class scores.
"""
class MultiBoxLoss(nn.Module):

    def __init__(self, priors_cxcy, threshold=0.5, neg_pos_ratio=3, alpha=1.):
        super(MultiBoxLoss, self).__init__()
        self.priors_cxcy = priors_cxcy
        self.priors_xy = cxcy_to_xy(priors_cxcy)
        self.threshold = threshold
        self.neg_pos_ratio = neg_pos_ratio
        self.alpha = alpha

        self.smooth_l1 = nn.L1Loss()
        self.cross_entropy = nn.CrossEntropyLoss(reduce=False)

    """ Forward Pass, returns multibox loss value
    predicted_locs: predicted locations/boxes w.r.t the 8732 prior boxes, a tensor of dimensions
    predicted_scores: class scores for each of the encoded locations/boxes, a tensor of dimensions
    boxes: true  object bounding boxes in boundary coordinates, a list of N tensors
    labels: true object labels, a list of N tensors
    """
    def forward(self, predicted_locs, predicted_scores, boxes, labels):
        batchSize = predicted_locs.size(0)
        numPriors = self.priors_cxcy.size(0)
        numClasses = predicted_scores.size(2)

        assert numPriors == predicted_locs.size(1) == predicted_scores.size(1)

        trueLocations = torch.zeros((batchSize, numPriors, 4), dtype=torch.float).to(device)
        trueClasses = torch.zeros((batchSize, numPriors), dtype=torch.long).to(device)

        # For each image in the batch
        for i in range(batchSize):
            numObjects = boxes[i].size(0)

            overlap = intersectionOverUnion(boxes[i],self.priors_xy)

            # For each prior, find the object that has the maximum overlap
            overlapForEachPrior, objectForEachPrior = overlap.max(dim=0)

            # We don't want a situation where an object is not represented in our positive (non-background) priors -
            # 1. An object might not be the best object for all priors, and is therefore not in object_for_each_prior.
            # 2. All priors with the object may be assigned as background based on the threshold (0.5).

            # To remedy this -
            # First, find the prior that has the maximum overlap for each object.
            _, priorForEachObject = overlap.max(dim=1)  # (N_o)

            # Then, assign each object to the corresponding maximum-overlap-prior. (This fixes 1.)
            objectForEachPrior[priorForEachObject] = torch.LongTensor(range(numObjects)).to(device)

            # To ensure these priors qualify, artificially give them an overlap of greater than 0.5. (This fixes 2.)
            overlapForEachPrior[priorForEachObject] = 1.

            # Labels for each prior
            labelForEachPrior = labels[i][objectForEachPrior]

            # Set priors whose overlaps with objects are less than the threshold to be background (no object)
            labelForEachPrior[overlapForEachPrior < self.threshold] = 0

            # Store
            trueClasses[i] = labelForEachPrior

            # Encode center-size object coordinates into the form we regressed predicted boxes to
            trueLocations[i] = cxcy_to_gcxgcy(xy_to_cxcy(boxes[i][objectForEachPrior]), self.priors_cxcy)

        # Identify priors that are positive (object/non-background)
        positivePriors = trueClasses != 0

        # Calculate Localization Loss

        # Localization loss is computed only over positive (non-background) priors
        localizationLoss = self.smooth_l1(predicted_locs[positivePriors], trueLocations[positivePriors])

        # Calculate Confidence Loss

        # Confidence loss is computed over positive priors and the most difficult (hardest) negative priors in each image
        # That is, FOR EACH IMAGE,
        # we will take the hardest (neg_pos_ratio * n_positives) negative priors, i.e where there is maximum loss
        # This is called Hard Negative Mining - it concentrates on hardest negatives in each image, and also minimizes pos/neg imbalance

        # Number of positive and hard-negative priors per image
        numPositives = positivePriors.sum(dim=1)
        numHardNegatives = self.neg_pos_ratio * numPositives

        # First, find the loss for all priors
        confidenceLossAll = self.cross_entropy(predicted_scores.view(-1, numClasses), trueClasses.view(-1))
        confidenceLossAll = confidenceLossAll.view(batchSize, numPriors)

        # We already know which priors are positive
        confidenceLossPositive = confidenceLossAll[positivePriors]

        # Next, find which priors are hard-negative
        # To do this, sort ONLY negative priors in each image in order of decreasing loss and take top n_hard_negatives

        confidenceLossNegative = confidenceLossAll.clone()  # (N, 8732)
        confidenceLossNegative[positivePriors] = 0.  # (N, 8732), positive priors are ignored (never in top n_hard_negatives)
        confidenceLossNegative, _ = confidenceLossNegative.sort(dim=1, descending=True)  # (N, 8732), sorted by decreasing hardness

        hardnessRanks = torch.LongTensor(range(numPriors)).unsqueeze(0).expand_as(confidenceLossNegative).to(device)
        hardNegatives = hardnessRanks < numHardNegatives.unsqueeze(1)

        confidenceLossHardNegatives = confidenceLossNegative[hardNegatives]

        confidenceLoss = (confidenceLossHardNegatives.sum() + confidenceLossPositive.sum()) / numPositives.sum().float()

        # Return Total Loss
        return confidenceLoss + self.alpha * localizationLoss