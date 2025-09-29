# CAP 5415 Course Project Fall 2023  
## Multi-Label Object Detection in Images

### Part I: Datasets
For this project, the VOC 2007 and VOC 2012 datasets were used, and can be downloaded here:  
[VOC 2007 Training Dataset](http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtrainval_06-Nov-2007.tar) 
and [VOC2012 Training Dataset](http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar)
and [VOC 2007 Testing Dataset](http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtest_06-Nov-2007.tar).  
*Note: The combined datasets will take about 3GB of space once extracted*  
  
Once downloaded and extracted, place the "VOC2007" and "VOC2012" folders into the "voc" 
folder in the same directory as the source code files.  
  
Go to **datasets.py** and the very bottom and change the **voc7** and **voc12** parameters
to the absolute path to the "VOC2007" and "VOC2012" that was downloaded and moved earlier  

    createDataSheets(voc7=r'YOUR ABSOLUTE PATH TO VOC2007 FOLDER HERE',
                     voc12=r'YOUR ABSOLUTE PATH TO VOC2012 FOLDER HERE',
                     outputFolder='./data')

Run **dataset.py**, this should take a couple of minutes, and produces JSON files for all of the images and their annoations.

### Part II: Training
For training the model, look at **train.py**...  

Checkpoints can be used to continue to train the model from a specific Epoch, look at the **/checkpoints**
directory for 'checkpoint.pth.tar' which is the pre-trained model at Epoch 53 (the best results of the 60),
Move/Delete/Rename this file to start training the model from scratch.  
  
When training the model from scratch,the following flags are in place:

    # True -- Saves Model Weights After every Epoch (Takes up a lot of Space)
    # False -- Save only the most current Model Weights (Much Less Space)
    saveAllEpochsWeights = False
    
    # File to Write Epoch Results to
    outputFile = open("output.txt", "a")

    # Flag to Write Training Results to Text File
    writeLogs = False

In my experience, training a single epoch takes about 15 minutes.

### Part III: Testing
In order to the test the mode, a checkpoint file is **required**. Using the included one is recommended.  

Testing the mode is as simple as running the **test.py** file and having the checkpoint file.    

The results are printed to the console.    

In my experience: Testing takes about 20-30 minutes

### Part IV: Running Object Detection on Your Own Images
Once the data is trained and a checkpoint file is generated, you can run the Object Detection
model on your own Images by running the **main.py** file. Make sure you have a **checkpoint.pth.tar** file or else this does not work  

Run **main.py** and give it a valid *.png* or *.jpg* when prompted to do so  
The program outputs an annotation image based on the model and what objects it believes it detects  


Press CTRL+S for Windows or CMD+S for MacOS if you want to save the image
