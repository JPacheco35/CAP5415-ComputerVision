# John Pacheco
# Course Project
# CAP 5415
# Fall 2023

from utils import *
from datasets import VOCDataset

# Progress Bar Framework
from tqdm import tqdm

# Neat Printing Format
from pprint import PrettyPrinter

# Get the device to use (CPU/GPU(cuda))
if torch.cuda.is_available() == True:
    device = "cuda"
else:
    device = "cpu"

"""DEBUG: PRINT CURRENT DEVICE USED"""
# print(device)


""" Evaluates Model by calculating Mean Accuracy Precision (mAP)"""


def main():
    # Format final Output
    prettyPrinter = PrettyPrinter()

    # Parameters
    dataFolder = './data'
    batch_size = 8
    workers = 4

    # Checkpoint File to Use (Epoch)
    checkpoint = 'checkpoints/checkpoint.pth.tar'

    # Load model checkpoint that is to be evaluated
    checkpoint = torch.load(checkpoint)
    model = checkpoint['model']
    model = model.to(device)
    model.eval()

    # Load the Test Data
    testDataset = VOCDataset(dataFolder, split='test')
    testLoader = torch.utils.data.DataLoader(testDataset, batch_size=batch_size, shuffle=False,
                                             collate_fn=testDataset.collate_fn, num_workers=workers, pin_memory=True)

    # Lists to store detected and ground truth boxes, labels, scores
    detectedBoxes = list()
    detectedClasses = list()
    detectedScores = list()

    trueBoxes = list()
    trueClasses = list()
    trueDifficulties = list()

    with torch.no_grad():
        # Run Through Every Batch
        for i, (images, boxes, labels, difficulties) in enumerate(tqdm(testLoader, desc='Evaluating')):

            '''DEBUG: ONLY TEST 3 BATCHES'''
            # print(i)
            # if(i == 3):
            #     break

            # Load Batch Images
            images = images.to(device)

            # Get Boxes and Class Predictions
            predictedBoxes, predictedClasses = model(images)

            # Detect objects in SSD output
            detectedBoxesBatch, detectedLabelsBatch, detectedClassesBatch = model.objectDetection(predictedBoxes,
                                                                                                  predictedClasses,
                                                                                                  minScore=0.01,
                                                                                                  maxOverlap=0.45,
                                                                                                  k=200)

            # Store this batch's results for mAP calculation
            boxes = [b.to(device) for b in boxes]
            labels = [l.to(device) for l in labels]
            difficulties = [d.to(device) for d in difficulties]

            detectedBoxes.extend(detectedBoxesBatch)
            detectedClasses.extend(detectedLabelsBatch)
            detectedScores.extend(detectedClassesBatch)

            trueBoxes.extend(boxes)
            trueClasses.extend(labels)
            trueDifficulties.extend(difficulties)

        # Calculate mAP
        APs, mAP = calculateMeanAveragePrecision(detectedBoxes, detectedClasses, detectedScores, trueBoxes, trueClasses,
                                                 trueDifficulties)

    # Print Results
    prettyPrinter.pprint(APs)
    print('\nMean Average Precision (mAP): %.3f' % mAP)


'''DEBUG: TEST FOR A NUMBER OF DIFFERENT EPOCH ONLY WORKS WITH MANY CHECKPOINT FILES'''
# def testEpochs():
#     # Format final Output
#     prettyPrinter = PrettyPrinter()
#
#     # Parameters
#     dataFolder = './data'
#     batch_size = 8
#     workers = 4
#
#
#     '''TESTING: TEST FOR MODEL AT EACH OF THESE EPOCHS'''
#     epochs = [75, 80, 85, 90, 95, 100]
#     for epoch in epochs:
#
#         print("Testing Epoch #" + str(epoch))
#         checkpoint = 'checkpoints/checkpointEPOCH' + str(epoch) + '.pth.tar'
#
#         # File to Write Epoch Results to
#         outputFile = open("results/epoch" + str(epoch) + "results.txt", "a")
#         prettyPrinterFile = PrettyPrinter(stream=outputFile)
#         # print(checkpoint)
#
#         checkpoint = torch.load(checkpoint)
#         model = checkpoint['model']
#         model = model.to(device)
#         model.eval()
#
#         # Load the Test Data
#         testDataset = VOCDataset(dataFolder, split='test')
#         testLoader = torch.utils.data.DataLoader(testDataset, batch_size=batch_size, shuffle=False,
#                                                  collate_fn=testDataset.collate_fn, num_workers=workers,
#                                                  pin_memory=True)
#
#         # Lists to store detected and ground truth boxes, labels, scores
#         detectedBoxes = list()
#         detectedClasses = list()
#         detectedScores = list()
#
#         trueBoxes = list()
#         trueClasses = list()
#         trueDifficulties = list()
#
#         with torch.no_grad():
#
#             # Run Through Every Batch
#             for i, (images, boxes, labels, difficulties) in enumerate(tqdm(testLoader, desc='Evaluating')):
#
#                 '''DEBUG: ONLY TEST 3 EPOCHS'''
#                 # print(i)
#                 # if (i == 1):
#                 #     break
#
#                 # Load Batch Images
#                 images = images.to(device)
#
#                 # Get Boxes and Class Predictions
#                 predictedBoxes, predictedClasses = model(images)
#
#                 # Detect objects in SSD output
#                 detectedBoxesBatch, detectedLabelsBatch, detectedClassesBatch = model.objectDetection(predictedBoxes,
#                                                                                                       predictedClasses,
#                                                                                                       minScore=0.01,
#                                                                                                       maxOverlap=0.45,
#                                                                                                       k=200)
#                 # Store this batch's results for mAP calculation
#                 boxes = [b.to(device) for b in boxes]
#                 labels = [l.to(device) for l in labels]
#                 difficulties = [d.to(device) for d in difficulties]
#
#                 detectedBoxes.extend(detectedBoxesBatch)
#                 detectedClasses.extend(detectedLabelsBatch)
#                 detectedScores.extend(detectedClassesBatch)
#
#                 trueBoxes.extend(boxes)
#                 trueClasses.extend(labels)
#                 trueDifficulties.extend(difficulties)
#
#             # Calculate mAP
#             APs, mAP = calculateMeanAveragePrecision(detectedBoxes, detectedClasses, detectedScores, trueBoxes,
#                                                      trueClasses, trueDifficulties)
#
#         # Print Results
#         prettyPrinter.pprint(APs)
#         prettyPrinterFile.pprint(APs)
#
#
#         print('\nMean Average Precision (mAP): %.3f' % mAP, file=outputFile)
#         print('\nMean Average Precision (mAP): %.3f' % mAP)
#
#         outputFile.close()


if __name__ == '__main__':
    main()

    # Run this to test for a number of different epochs (CHECKPOINT FILES REQUIRED)
    # testEpochs()