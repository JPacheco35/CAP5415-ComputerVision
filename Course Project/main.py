# John Pacheco
# Course Project
# CAP 5415
# Fall 2023

import PIL
import tkinter as tk
from tkinter import filedialog
from detect import annotateImage

# This runs when you run the file
if __name__ == '__main__':
    # File Explorer Prompt asking User for JPEG/PNG FILE
    root = tk.Tk()
    root.withdraw()
    imagePath = filedialog.askopenfilename(
        title="Select a JPEG file",
        filetypes=(("JPEG files", "*.jpg;*.jpeg,*.png"), ("All files", "*.*"))
    )

    # Perform Object Detection on Selected Image
    if imagePath:
        print("Selected file:", imagePath)

        image = PIL.Image.open(imagePath, mode='r')
        image = image.convert('RGB')
        annotateImage(image, classThreshold=0.2, maxOverlap=0.45, k=200).show()

    root.destroy() 