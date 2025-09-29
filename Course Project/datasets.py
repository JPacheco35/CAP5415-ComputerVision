# John Pacheco
# Course Project
# CAP 5415
# Fall 2023

import torch
from torch.utils.data import Dataset
import json
import os
from PIL import Image
from utils import transformImage, createDataSheets

# Get the device to use (CPU/GPU(cuda))
if torch.cuda.is_available() == True:
    device = "cuda"
else:
    device = "cpu"

"""DEBUG: PRINT CURRENT DEVICE USED"""
# print(device)


""" Dataset class for VOC 2007 and VOC 2012
    dataFolder: folder where dataset is downloaded to
    split: split, TRAIN or TEST, uses that portion of the dataset
"""
class VOCDataset(Dataset):

    def __init__(self, dataFolder, split):
        self.split = split.upper()

        # Split Data into Training and Testing
        assert self.split in {'TRAIN', 'TEST'}

        self.data_folder = dataFolder

        # Read Images
        with open(os.path.join(dataFolder, self.split + 'Images.json'), 'r') as j:
            self.images = json.load(j)

        # Read in Annotations
        with open(os.path.join(dataFolder, self.split + 'Annotations.json'), 'r') as j:
            self.objects = json.load(j)

        assert len(self.images) == len(self.objects)


    def __getitem__(self, i):
        # Read image
        image = Image.open(self.images[i], mode='r')
        image = image.convert('RGB')

        # Read objects in this image (bounding boxes, labels, difficulties)
        objects = self.objects[i]
        boxes = torch.FloatTensor(objects['boxes'])  # (n_objects, 4)
        labels = torch.LongTensor(objects['labels'])  # (n_objects)
        difficulties = torch.ByteTensor(objects['difficulties'])  # (n_objects)

        # Apply transformations
        image, boxes, labels, difficulties = transformImage(image, boxes, labels, difficulties, split=self.split)

        # Return Image and Annotation Data
        return image, boxes, labels, difficulties

    def __len__(self):
        return len(self.images)


    """ How to combine different size tensors
    batch: multiple tensors of dataset images
    """
    def collate_fn(self, batch):

        # Set up Lists
        images = list()
        boxes = list()
        labels = list()
        difficulties = list()

        # Add All Data to the lists
        for b in batch:
            images.append(b[0])
            boxes.append(b[1])
            labels.append(b[2])
            difficulties.append(b[3])

        # Return Combined Lists
        images = torch.stack(images, dim=0)
        return images, boxes, labels, difficulties


''' Run this file to create JSON files of Images, and Annotations, Replace with respective directories '''
if __name__ == '__main__':
    createDataSheets(voc7=r'C:\Users\johnp\PycharmProjects\CAP5150\Multi-Object-Label-VOC\voc\VOC2007',
                     voc12=r'C:\Users\johnp\PycharmProjects\CAP5150\Multi-Object-Label-VOC\voc\VOC2012',
                     outputFolder='./data')