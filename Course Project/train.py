# John Pacheco
# Course Project
# CAP 5415
# Fall 2023

import torch.optim
import torch.utils.data
from tqdm import tqdm

from ObjectionDetectionModel import ObjectDetectionModel
from datasets import VOCDataset
from utils import *

# Get the device to use (CPU/GPU(cuda))
if torch.cuda.is_available() == True:
    device = "cuda"
else:
    device = "cpu"

"""DEBUG: PRINT CURRENT DEVICE USED"""
# print(device)

# True -- Saves Model Weights After every Epoch (Takes up alot of Space)
# False -- Save only the most current Model Weights (Much Less Space)
saveAllEpochsWeights = True

# Train Model for this many epochs
maxEpochs = 6000

# JSON files should be located at ./data/... where '.' is the directory this file is in
data_folder = './data'

# File to Write Epoch Results to
outputFile = open("output.txt", "a")

# Flag to Write Training Results to Text File
writeLogs = True


''' Main Training Function: Trains a Model until 100 Epochs'''
def main():
    # 21 Different Classes (20 Objects + 1 Background)
    numClasses = len(labelMap)

    # Training Parameters
    '''Note ---> Batch Size 128 crashes my computer'''
    batchSize = 8
    numWorkers = 4
    learningRate = 0.001
    weightDecay = 0.0005
    momentum = 0.9

    '''DEBUG: Print the Device to be used'''
    # print(device)

    # Load most recent epoch checkpoint if it exists (should be placed in same directory as this file)
    if os.path.exists('checkpoints/checkpoint.pth.tar') == True:
        checkpoint = 'checkpoints/checkpoint.pth.tar'

    # Otherwise, start over from epoch 1
    else:
        checkpoint = None

    '''DEBUG: Print Checkpoint File'''
    # print(str(checkpoint))

    # Case 1: No Checkpoint File --- Start from scratch, Epoch #1
    if checkpoint is None:

        # Reset Epoch Number
        currentEpoch = 0

        # Set Model
        model = ObjectDetectionModel(numClasses=numClasses)

        # Initialize the optimizer, with twice the default learning rate for biases, as in the original Caffe repo
        biases = list()
        notBiases = list()

        # Load in Weights and Biases from the checkpointFile
        for paramName, param in model.named_parameters():
            if param.requires_grad:
                if paramName.endswith('.bias'):
                    biases.append(param)
                else:
                    notBiases.append(param)

        # Use SGD for Optimizer
        optimizer = torch.optim.SGD(params=[{'params': biases, 'lr': 2 * learningRate}, {'params': notBiases}],
                                    lr=learningRate, momentum=momentum, weight_decay=weightDecay)

    # Case 2: There is a Checkpoint File --- Pick up on the epoch where it left off.
    else:

        # Load Current Checkpoint File
        checkpoint = torch.load(checkpoint)

        # Grab Current Epoch Number
        currentEpoch = checkpoint['epoch'] + 1
        print('\nLoaded Checkpoint from Epoch %d.\n' % currentEpoch)

        # Get Model and Optimizer Used
        model = checkpoint['model']
        optimizer = checkpoint['optimizer']

    # Move to default device
    model = model.to(device)
    criterion = MultiBoxLoss(priors_cxcy=model.priorsCXCY).to(device)

    # Load Training Data
    trainDataset = VOCDataset(data_folder, split='train')
    trainLoader = torch.utils.data.DataLoader(trainDataset, batch_size=batchSize, shuffle=True,
                                              collate_fn=trainDataset.collate_fn, num_workers=numWorkers,
                                              pin_memory=True)

    # Train Until We Reach the max number of Epochs
    for epoch in range(currentEpoch, maxEpochs):

        '''DEBUG: LOG TIME TO TRAIN EPOCH'''
        # startTime = time.time()

        # Train Model for 1 Epoch
        train(trainLoader=trainLoader,
              model=model,
              criterion=criterion,
              optimizer=optimizer,
              epoch=epoch)

        '''DEBUG: SHOW TIME TAKEN TO TRAIN MODEL'''
        # endTime = time.time()
        # totalTime = endTime - startTime
        # print("Training Time for Epoch = " + str(totalTime / 60) + " minutes")

        state = {'epoch': epoch,
                 'model': model,
                 'optimizer': optimizer}

        '''DEBUG: Save Current Epoch's Model for Testing'''
        '''NOTE: This Takes up a lot of space'''

        # Save Current Epoch Model as well
        if saveAllEpochsWeights:
            checkpointPath = 'checkpoints/checkpointEPOCH' + str(epoch + 1) + '.pth.tar'
            torch.save(state, checkpointPath)

        # Save as Latest Epoch Model
        checkpointPath = 'checkpoints/checkpoint.pth.tar'
        torch.save(state, checkpointPath)


"""
    Trains Model for 1 Epoch
        trainLoader: Training Data
        model: Model
        criterion: Loss Function
        optimizer: Optimizer
        epoch: Epoch Number
"""
def train(trainLoader, model, criterion, optimizer, epoch):
    # Set Model to Training Mode
    model.train()

    # Collect Losses for the Average Loss Later
    losses = AverageMeter()

    # Go Through Every Batch (# of Images / Batch Size)
    for i, (images, boxes, labels, _) in enumerate(tqdm(trainLoader, desc='Evaluating')):

        # Move Batch Images and Ground Truths to Device
        images = images.to(device)

        # Get Ground Truths for Images
        boxes = [box.to(device) for box in boxes]
        labels = [label.to(device) for label in labels]

        # Calculate Predictions for Boxes and Labels
        predictedBox, predictedScores = model(images)

        # Calculate Loss
        loss = criterion(predictedBox, predictedScores, boxes, labels)

        # Reset optimizer gradients. Avoids grad accumulation (accumulation used in RNN).
        optimizer.zero_grad()

        # Computes gradient based on final loss
        loss.backward()

        # Update the Model
        optimizer.step()

        # Add the Loss Value to the List (For Calculating Average Loss later)
        losses.update(loss.item(), images.size(0))

        '''DEBUG: PRINT CURRENT BATCH NUMBER IN THE EPOCH'''
        # print(str(i)+"/2068")
        # print(str(loss))

    ''' Once Training for Epoch is Done'''

    # Print Average Loss
    print("Epoch " + str(epoch+1) + "  :\tAverage Loss: {loss.avg:.4f}\t".format(loss=losses))

    # Write to File if flag is true
    if(writeLogs):
        outputFile = open("output.txt", "a")
        print("Epoch " + str(epoch+1) + "  :\tAverage Loss: {loss.avg:.4f}\t".format(loss=losses), file=outputFile)
        outputFile.close()


# This runs when you run the file
if __name__ == '__main__':
    main()
