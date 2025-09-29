from __future__ import print_function
import argparse
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torch.utils.tensorboard import SummaryWriter
from ConvNet import ConvNet
import argparse
import numpy as np
import matplotlib.pyplot as plt

# Text File to Write Results
outputFile = open("output.txt", "a")

# Used for Running All Models at Once
#i = 1

def train(model, device, train_loader, optimizer, criterion, epoch, batch_size):
    '''
    Trains the model for an epoch and optimizes it.
    model: The model to train. Should already be in correct device.
    device: 'cuda' or 'cpu'.
    train_loader: dataloader for training samples.
    optimizer: optimizer to use for model parameter updates.
    criterion: used to compute loss for prediction and target
    epoch: Current epoch to train for.
    batch_size: Batch size to be used.
    '''

    # Set model to train mode before each epoch
    model.train()

    # Empty list to store losses
    losses = []
    correct = 0

    # Iterate over entire training samples (1 epoch)
    for batch_idx, batch_sample in enumerate(train_loader):
        data, target = batch_sample

        # Push data/label to correct device
        data, target = data.to(device), target.to(device)

        # Reset optimizer gradients. Avoids grad accumulation (accumulation used in RNN).
        optimizer.zero_grad()

        # Do forward pass for current set of data
        output = model(data.float())

        # ======================================================================
        # Compute loss based on criterion
        # ----------------- YOUR CODE HERE ----------------------

        loss = criterion(output, target)
        #print(loss)

        # Remove NotImplementedError and assign correct loss function.
        # loss = NotImplementedError()

        # Computes gradient based on final loss
        loss.backward()

        # Store loss
        losses.append(loss.item())

        # Optimize model parameters based on learning rate and gradient
        optimizer.step()

        # Get predicted index by selecting maximum log-probability
        pred = output.argmax(dim=1, keepdim=True)

        # ======================================================================
        # Count correct predictions overall
        # ----------------- YOUR CODE HERE ----------------------

        for i in range(len(pred)):
            if pred[i] == target[i]:
                correct += 1

        # Remove NotImplementedError and assign counting function for correct predictions.
        # correct = NotImplementedError()


    train_loss = float(np.mean(losses))
    train_acc = correct / ((batch_idx+1) * batch_size)

    # Write to output.txt
    outputFile.write('Train set: Average loss: {:.4f}, Accuracy: {}/{} ({:.0f}%)\n'.format(
        float(np.mean(losses)), correct, (batch_idx+1) * batch_size,
        100. * correct / ((batch_idx+1) * batch_size)))

    #print('Train set: Average loss: {:.4f}, Accuracy: {}/{} ({:.0f}%)\n'.format(
         # float(np.mean(losses)), correct, (batch_idx+1) * batch_size,
         # 100. * correct / ((batch_idx+1) * batch_size)))

    return train_loss, train_acc


def test(model, device, test_loader, criterion):
    '''
    Tests the model.
    model: The model to train. Should already be in correct device.
    device: 'cuda' or 'cpu'.
    test_loader: dataloader for test samples.
    '''

    # Set model to eval mode to notify all layers.
    model.eval()

    losses = []
    correct = 0

    # Set torch.no_grad() to disable gradient computation and backpropagation
    with torch.no_grad():
        for batch_idx, sample in enumerate(test_loader):
            data, target = sample
            data, target = data.to(device), target.to(device)

            # Predict for data by doing forward pass
            output = model(data)

            # ======================================================================
            # Compute loss based on same criterion as training
            # ----------------- YOUR CODE HERE ----------------------

            loss = criterion(output, target)
            #print(loss)

            # Remove NotImplementedError and assign correct loss function.
            # Compute loss based on same criterion as training
            # loss = NotImplementedError()

            # Append loss to overall test loss
            losses.append(loss.item())

            # Get predicted index by selecting maximum log-probability
            pred = output.argmax(dim=1, keepdim=True)

            # ======================================================================
            # Count correct predictions overall
            # ----------------- YOUR CODE HERE ----------------------

            for i in range(len(pred)):
                if pred[i] == target[i]:
                    correct += 1

            # Remove NotImplementedError and assign counting function for correct predictions.
            # correct = NotImplementedError()

    #print(losses)

    test_loss = float(np.mean(losses))
    accuracy = 100. * correct / len(test_loader.dataset)

    # write to output.txt
    outputFile.write('Test set: Average loss: {:.4f}, Accuracy: {}/{} ({:.0f}%)\n'.format(
        test_loss, correct, len(test_loader.dataset), accuracy))

    #print('Test set: Average loss: {:.4f}, Accuracy: {}/{} ({:.0f}%)\n'.format(
       # test_loss, correct, len(test_loader.dataset), accuracy))

    return test_loss, accuracy


def run_main(FLAGS):
    # Check if cuda is available
    use_cuda = torch.cuda.is_available()

    # Set proper device based on cuda availability
    device = torch.device("cuda" if use_cuda else "cpu")

    print("Torch device selected: %s \n" % str(device))
    outputFile.write("Torch device selected: " + str(device) + "\n")

    # Initialize the model and send to device
    model = ConvNet(FLAGS.mode).to(device)


    # ======================================================================
    # Define loss function.
    # ----------------- YOUR CODE HERE ----------------------

    criterion = nn.CrossEntropyLoss()

    # Remove NotImplementedError and assign correct loss function.
    # criterion = NotImplementedError()


    # ======================================================================
    # Define optimizer function.
    # ----------------- YOUR CODE HERE ----------------------

    # Using Stochastic Gradient Descent
    optimizer = optim.SGD(model.parameters(), lr=FLAGS.learning_rate)

    # Remove NotImplementedError and assign appropriate optimizer with learning rate and other parameters.
    # optimizer = NotImplementedError()


    # Create transformations to apply to each data sample
    # Can specify variations such as image flip, color flip, random crop, ...
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # Load datasets for training and testing
    # Inbuilt datasets available in torchvision (check documentation online)
    dataset1 = datasets.MNIST('./data/', train=True, download=True,
                              transform=transform)
    dataset2 = datasets.MNIST('./data/', train=False,
                              transform=transform)
    train_loader = DataLoader(dataset1, batch_size=FLAGS.batch_size,
                              shuffle=True, num_workers=2)
    test_loader = DataLoader(dataset2, batch_size=FLAGS.batch_size,
                             shuffle=False, num_workers=2)

    best_accuracy = 0.0

    # These 4 arrays store the results for each epoch, which are used for graphing later
    trainingLoss = []
    testingLoss = []

    trainingAcc = []
    testingAcc = []

    # Run training for n_epochs specified in config
    for epoch in range(1, FLAGS.num_epochs + 1):

        # Write to output.txt
        print("------ EPOCH: %d/%d ------" % (epoch,FLAGS.num_epochs))
        outputFile.write("------ EPOCH: %d/%d ------\n" % (epoch,FLAGS.num_epochs))

        # Training Data
        train_loss, train_accuracy = train(model, device, train_loader,
                                           optimizer, criterion, epoch, FLAGS.batch_size)

        # Testing Data
        test_loss, test_accuracy = test(model, device, test_loader, criterion)

        # Update accuracy if we have new best
        if test_accuracy > best_accuracy:
            best_accuracy = test_accuracy

        # Add Epoch's Loss and Accuracy for Graphing Later
        trainingLoss.append(train_loss)
        trainingAcc.append((train_accuracy)*100) # Stored as Percentage

        testingLoss.append(test_loss)
        testingAcc.append(test_accuracy)


    ''' Code for Generating Graphs (Comment Out in Final Submission) '''

    # #Plot Graph for Average Loss Over Epochs
    # fig, ax = plt.subplots(figsize=(8, 6))
    # plt.title("Average Loss over Time")
    # ax.plot(trainingLoss, label='Training')
    # ax.plot(testingLoss, label='Testing')
    # plt.xlabel('Epoch')
    # plt.ylabel('Average Loss')
    # plt.legend()
    # plt.savefig('loss' + str(i) + '.png')
    # #plt.show()
    #
    # #Plot Graph for Accuracy Over Epochs
    # fig, ax = plt.subplots(figsize=(8, 6))
    # plt.title("Accuracy over Time")
    # ax.plot(trainingAcc, label='Training')
    # ax.plot(testingAcc, label='Testing')
    # plt.xlabel('Epoch')
    # plt.ylabel('Accuracy (%)')
    # plt.legend()
    # plt.savefig('acc' + str(i) + '.png')
    # #plt.show()

    ''' Graph Code End '''

    outputFile.write("------ Final Result ------\n")
    outputFile.write("Accuracy is {:2.2f}%\n".format(best_accuracy))
    outputFile.write("Training and Evaluation Finished.\n\n")

    #print("accuracy is {:2.2f}".format(best_accuracy))
    #print("Training and evaluation finished")


if __name__ == '__main__':
    # Set parameters for Sparse Autoencoder
    parser = argparse.ArgumentParser('CNN Exercise.')
    parser.add_argument('--mode',
                        type=int, default=1,
                        help='Select mode between 1-5.')
    parser.add_argument('--learning_rate',
                        type=float, default=0.1,
                        help='Initial learning rate.')
    parser.add_argument('--num_epochs',
                        type=int,
                        default=60,
                        help='Number of epochs to run trainer.')
    parser.add_argument('--batch_size',
                        type=int, default=10,
                        help='Batch size. Must divide evenly into the dataset sizes.')
    parser.add_argument('--log_dir',
                        type=str,
                        default='logs',
                        help='Directory to put logging.')

    FLAGS = None
    FLAGS, unparsed = parser.parse_known_args()

    outputFile.write("Parameters -- Mode: %d  Learning Rate: %.2f  Number of Epochs : %d  Batch Size: %d" % (FLAGS.mode, FLAGS.learning_rate, FLAGS.num_epochs, FLAGS.batch_size))
    print("Parameters -- Mode: %d  Learning Rate: %.2f  Number of Epochs : %d  Batch Size: %d\n" % (FLAGS.mode, FLAGS.learning_rate, FLAGS.num_epochs, FLAGS.batch_size))

    run_main(FLAGS)
    outputFile.close()

    # RUN ALL MODELS CODE -- Comment out of Final Submission
    # # '''MODEL 1'''
    # i = 1
    # FLAGS.mode = 1
    # FLAGS.learning_rate = 0.1
    # FLAGS.num_epochs = 60
    # FLAGS.batch_size = 10
    # outputFile.write("Training Model 1:\n")
    # outputFile.write("Parameters -- Mode: %d  Learning Rate: %.2f  Number of Epochs : %d  Batch Size: %d\n" % (FLAGS.mode, FLAGS.learning_rate, FLAGS.num_epochs, FLAGS.batch_size))
    # run_main(FLAGS)
    #
    # #
    # # '''MODEL 2'''
    # i = 2
    # FLAGS.mode = 2
    # FLAGS.learning_rate = 0.1
    # FLAGS.num_epochs = 60
    # FLAGS.batch_size = 10
    # outputFile.write("Training Model 2:\n")
    # outputFile.write("Parameters -- Mode: %d  Learning Rate: %.2f  Number of Epochs : %d  Batch Size: %d\n" % (FLAGS.mode, FLAGS.learning_rate, FLAGS.num_epochs, FLAGS.batch_size))
    #
    # run_main(FLAGS)
    # #
    # # '''MODEL 3'''
    # i = 3
    # FLAGS.mode = 3
    # FLAGS.learning_rate = 0.03
    # FLAGS.num_epochs = 60
    # FLAGS.batch_size = 10
    # outputFile.write("Training Model 3:\n")
    # outputFile.write("Parameters -- Mode: %d  Learning Rate: %.2f  Number of Epochs : %d  Batch Size: %d\n" % (FLAGS.mode, FLAGS.learning_rate, FLAGS.num_epochs, FLAGS.batch_size))
    # #print("Parameters -- Mode: %d  Learning Rate: %.2f  Number of Epochs : %d  Batch Size: %d\n" % (FLAGS.mode, FLAGS.learning_rate, FLAGS.num_epochs, FLAGS.batch_size))
    # run_main(FLAGS)
    #
    # '''MODEL 4'''
    # i = 4
    # FLAGS.mode = 4
    # FLAGS.learning_rate = 0.03
    # FLAGS.num_epochs = 60
    # FLAGS.batch_size = 10
    # outputFile.write("Training Model 4:\n")
    # outputFile.write("Parameters -- Mode: %d  Learning Rate: %.2f  Number of Epochs : %d  Batch Size: %d\n" % (FLAGS.mode, FLAGS.learning_rate, FLAGS.num_epochs, FLAGS.batch_size))
    # run_main(FLAGS)
    #
    # '''MODEL 5'''
    # i = 5
    # FLAGS.mode = 5
    # FLAGS.learning_rate = 0.03
    # FLAGS.num_epochs = 40
    # FLAGS.batch_size = 10
    # outputFile.write("Training Model 5:\n")
    # outputFile.write("Parameters -- Mode: %d  Learning Rate: %.2f  Number of Epochs : %d  Batch Size: %d\n" % (FLAGS.mode, FLAGS.learning_rate, FLAGS.num_epochs, FLAGS.batch_size))
    # run_main(FLAGS)
