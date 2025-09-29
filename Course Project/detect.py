# John Pacheco
# Course Project
# CAP 5415
# Fall 2023

# References
# https://github.com/Guillem96/ssd-pytorch/blob/main/ssd/viz.py
# https://debuggercafe.com/ssd300-vgg16-backbone-object-detection-with-pytorch-and-torchvision/
# https://github.com/shoumikchow/bbox-visualizer/blob/master/bbox_visualizer/bbox_visualizer.py
# https://github.com/baasitsharief/drawBB/blob/master/main.py


from torchvision import transforms
from utils import *
from PIL import ImageDraw, ImageFont

# Get the device to use (CPU/GPU(cuda))
if torch.cuda.is_available() == True:
    device = "cuda"
else:
    device = "cpu"

"""DEBUG: PRINT CURRENT DEVICE USED"""
# print(device)

# Load model checkpoint
"""DEBUG: RUN DETECTION WITH DIFFERENT EPOCH WEIGHTS"""
checkpoint = ('checkpoints/checkpoint.pth.tar')
# checkpoint = 'checkpoints/checkpointEPOCH53.pth.tar' # Note: Put path to checkpoint file here
checkpoint = torch.load(checkpoint)

# Load Model
model = checkpoint['model']
model = model.to(device)
model.eval()


""" Performs Object Detection with trained model, outputs annotated image 
    originalImage: image to process
    classThreshold: min value to match object with a specific class
    maxOverlap: max value to avoid Non-Maxima Suppression (NMS)
    k: number of top values to keep when making class prediction
"""
def annotateImage(originalImage, classThreshold, maxOverlap, k):

    # Resize to 300x300, Convert to Tensor, and Normalize Image
    image = transforms.Resize((300,300))(originalImage)
    image = transforms.ToTensor()(image)
    image = transforms.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])(image)

    # Move to Device
    image = image.to(device)

    # Pass to Model for processing and return predictions
    predictedBoxes, predictedClasses = model(image.unsqueeze(0))

    # Get Box Coordinates, Labels
    detectedBoxes, detectedClasses, detectedScores = model.objectDetection(predictedBoxes, predictedClasses, minScore=classThreshold, maxOverlap=maxOverlap, k=k)

    # Move detections to the CPU (Otherwise it Crashes on CUDA)
    detectedBoxes = detectedBoxes[0].to('cpu')

    # Revert Image Back to its original size (300x300 is used for model)
    originalImageSize = torch.FloatTensor([originalImage.width, originalImage.height, originalImage.width, originalImage.height]).unsqueeze(0)

    # Scale Up Bounding Boxes Coordinates As Well
    detectedBoxes = detectedBoxes * originalImageSize

    # Decode class integer labels (Use CPU, otherwise it crashes on CUDA)
    detectedClasses = [reverseLabelMap[l] for l in detectedClasses[0].to('cpu').tolist()]

    """DEBUG: PRINT CLASSES DETECTED"""
    # print(detectedClasses)

    """DEBUG: PRINT BOUNDING BOX COORDINATES"""
    # print(detectedBoxes)

    # Special Case: Nothing was detected, so nothing to annotate
    if detectedClasses == ['background']:
        return originalImage

    # Used for Drawing the Bounding Boxes and Labels
    annotatedImage = originalImage
    drawing = ImageDraw.Draw(annotatedImage)

    # Set Font and Font Size (Font Size is 4% of Image Width)
    font = ImageFont.truetype(font="./arial.ttf",size=int(originalImage.width/25))

    # Draw Boxes and Label for Each Detection
    for i in range(detectedBoxes.size(0)):

        # Draw Boxes using passed coordinates
        boxLocation = detectedBoxes[i].tolist()
        drawing.rectangle(xy=boxLocation, outline=labelColorMap[detectedClasses[i]], width=int(originalImage.width/200))

        # Draw TextBox for Label and the Label itself

        # Use All Caps Pixel Size
        textSize = font.getsize(detectedClasses[i].upper())

        # Place Text Directly Above Top Left Corner
        textLocation = [boxLocation[0] + 2., boxLocation[1] - textSize[1]]
        textBoxLocation = [boxLocation[0], boxLocation[1] - textSize[1], boxLocation[0] + textSize[0] + 4.,boxLocation[1]]

        # Draw Text Box
        drawing.rectangle(xy=textBoxLocation, fill=labelColorMap[detectedClasses[i]], width=(int(originalImage.width/250)))

        # Draw Text Itself
        drawing.text(xy=textLocation, text=detectedClasses[i].upper(),font=font)

    return annotatedImage