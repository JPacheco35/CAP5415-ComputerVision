# John Pacheco // CAP 5415 // Fall 2023 // PA1

import numpy as np
import cv2
import math
import matplotlib.pyplot as plt

'''
1D Gaussian Function
Inputs: 
  x: x-value
  sigma: standard deviation(s)
Returns G(sigma,x), where G() is the Gaussian Function (1D)
'''
def gaussian_function(sigma, x):
    if sigma == 0:
        return 0
    return (1/(np.sqrt(2*(np.pi)*(sigma ** 2)))) * np.exp(((-x ** 2)/(2 * (sigma ** 2))))


'''
Creates Gaussian Kernel (1 Dimensional)
Inputs: 
  size: width of the filter
  sigma: standard deviation
Returns a 1x(size) and a (size)x1 Gaussian Kernels 
'''
def gaussian_kernel(size, sigma):
    x = np.array(list(range(-int(size / 2), int(size / 2 + 1))))
    G_x = gaussian_function(sigma,x)
    Gx = G_x.reshape((-1, size))  # 1 x Size filter
    Gy = Gx.reshape((size, -1))  # Size x 1 filter
    return Gx, Gy


'''
Creates 1st derviative gaussian Kernel (1 Dimensional)
Inputs: 
  Gx: Derivative Mask in X-Direction
  Gy: Derivative Mask in Y-Direction 
  size: width of the filter
  Note: Both Masks should be of size (1xN) and (Nx1) respectively
Returns a 1x(size) and a (size)x1 1D Derivative Gaussian Kernels 
'''
def gaussian_first_derivative_kernel(Gx,Gy):
    # backwards derivative in x/y directions
    x = np.array([[-1], [0], [1]])
    y = np.array([[-1, 0, 1]])

    # making new derivative masks
    dx = np.matmul(Gx.T, x.T)
    dy = np.matmul(y.T, Gy.T)

    return dx, dy


'''
Performs convolution along x and y axis, based on kernel size.
Assumes input image is 1 channel (Grayscale)
Inputs: 
  image: H x W shape numpy array (C=1) --> 2D Array
  kernel: K_H x K_W shape numpy array (for example, 3x1 for 1 dimensional filter for y-component)
Returns:
  H x W Image convolved with kernel
'''
def convolution(image, kernel):
    # flip the kernel
    kernel = np.flipud(np.fliplr(kernel))

    # stores the result
    output = np.zeros_like(image)

    # pad with 0s
    image_padded = np.zeros((image.shape[0] + 2, image.shape[1] + 2))
    image_padded[1:-1, 1:-1] = image

    # traverse entire matrix, every spot
    for x in range(image.shape[1]):
        for y in range(image.shape[0]):
            # element-wise multiplication of the kernel and the image
            output[y, x] = (kernel * image_padded[y: y+3, x: x+3]).sum()

    return output


"""
Method to compute the magnitude(gradient) of the convolved image along the X and Y direction
:param Ix: The convoluted image along X direction
:param Iy: The convoluted image along Y direction
:return: The resultant magnitude
"""
def magnitude(Ix, Iy):
    return np.sqrt(np.square(Ix) + np.square(Iy))



'''
Performs non-maxima supression for given magnitude and orientation.
Returns output with nms applied. Also return a colored image based on gradient direction for maximum value.
'''
def non_max_suppression(det, phase):
    phase = phase * 180 / math.pi
    phase[phase < 0] += 180
    output = np.zeros_like(det)

    for x in range(1, det.shape[0] - 1):
        for y in range(1, det.shape[1] - 1):

            # check all 4 directions of neighboring pixels (90,180,270,360)
            if (0 <= phase[x, y] < 22.5) or (157.5 <= phase[x, y] <= 180):
                upperPixel = det[x, y + 1]
                lowerPixel = det[x, y - 1]

            elif 22.5 <= phase[x, y] < 67.5:
                upperPixel = det[x + 1, y - 1]
                lowerPixel = det[x - 1, y + 1]

            elif 67.5 <= phase[x, y] < 112.5:
                upperPixel = det[x + 1, y]
                lowerPixel = det[x - 1, y]

            elif 112.5 <= phase[x, y] < 157.5:
                upperPixel = det[x - 1, y - 1]
                lowerPixel = det[x + 1, y + 1]

            else:
                upperPixel = 0
                lowerPixel = 0

            # keep if inside the threshold
            if (det[x, y] >= upperPixel) and (det[x, y] >= lowerPixel):
                output[x, y] = det[x, y]
            else:
                output[x, y] = 0
    return output


"""
Method to compute the gradient direction of the convolved image
:param Ix: The convoluted image along X direction
:param Iy: The convoluted image along Y direction
:return: The resultant direction
"""
def direction(Ix, Iy):
    return np.arctan2(Iy, Ix)


"""
Method to apply hysteresis thresholding on an image
:param img: Numpy array representing the image after NMS
:param low_ratio: lower threshold limit
:param high_ratio: higher threshold limit
:return: Numpy array representing the image after thresholding
"""
def hysteresisThresholding(img, low_ratio, high_ratio):
    # result stored here
    output = np.zeros_like(img)

    # grab dimensions of image
    rows, cols = output.shape

    # traverse every pixel in matrix
    for i in range(rows):
        for j in range(cols):

            # above high_ratio: mark as edge
            if img[i, j] > high_ratio:
                output[i, j] = 255

            # below low_ratio: mark as dead (non-edge)
            elif img[i, j] < low_ratio:
                output[i, j] = 0

            # between low_ratio and high_ratio: check neighboring pixels
            elif low_ratio <= img[i, j] <= high_ratio:
                visited = np.zeros_like(output)

                if DFS(output, i, j, visited):
                    # if method returns True, pixel belongs to an edge
                    output[i, j] = 255

                else:
                    # otherwise, it doesn't. color it black
                    output[i, j] = 0

    return output


"""
Method to find connected edges, used in hysteresis thresholding
Implements a depth-first search algorithm to find connected edges
:param image: Matrix representation of image
:param i: row index
:param j: column index
:param visited: Matrix to keep a track of visited edges
:return: A boolean indicating whether the edge is connected or not
"""
def DFS(image, i, j, visited):
    if (i > 0 and j > 0) and (i < image.shape[0] and j < image.shape[1] and visited[i, j] == 0):
        # mark pixel as visited
        visited[i, j] = 1

        # neighbor is dead (non-edge)
        if image[i, j] == 0:
            return False

        # neighbor is an edge
        elif image[i, j] == 255:
            return True

        # check neighbors DFS-style, true if neighbor is an edge, false if not
        else:
            return (DFS(image, i - 1, j, visited) or DFS(image, i + 1, j, visited) or
                    DFS(image, i, j - 1, visited) or DFS(image, i, j + 1, visited) or
                    DFS(image, i - 1, j - 1, visited) or DFS(image, i - 1, j + 1, visited) or
                    DFS(image, i + 1, j - 1, visited) or DFS(image, i + 1, j + 1, visited))

    # none of the neighbors are edges
    return False


"""
Method to use all of the above functions in the Canny Edge Detector
:param path : file path to image 
:param sigma: standard deviation value for gaussian
:return: Mathplot that shows every step of the process
"""
def canny_edge_detector(path,sigma):

    # Hysteresis Thresholding Bounds
    low = 85
    high = 105

    # Define Layout of Data Graphs (4x2)
    rows = 2
    columns = 4
    fig = plt.figure(figsize=(30, 7))
    plt.suptitle("Results: Sigma = " + str(sigma) + ", Low = " + str(low) + ", High = " + str(high))




    # 1. Read Image into Matrix
    image = cv2.imread(path,cv2.IMREAD_GRAYSCALE)
    I = np.array(image)

    ''' Add Base Image to Graph '''
    fig.add_subplot(rows, columns, 1)
    plt.title("Base Image")
    plt.imshow(cv2.cvtColor(I, cv2.COLOR_BGR2RGB))


    # 2. Create Gaussian Mask
    Gx,Gy = gaussian_kernel(3,sigma)


    # 3. Create Derivative Gaussian Mask
    Dx,Dy = gaussian_first_derivative_kernel(Gx,Gy)


    # 4. Convolve Gaussian Masks with Base Image

    ''' Convolve Base Image with Gaussian-X '''
    Ix = convolution(I,Gx)
    print(cv2.imwrite("Ix.jpg", Ix))

    ''' Add Gaussian-X to Graph '''
    fig.add_subplot(rows, columns, 2)
    plt.title("Convolved with Gaussian-X")
    plt.imshow(cv2.cvtColor(Ix, cv2.COLOR_BGR2RGB))

    ''' Convolve Base Image with Gaussian-Y '''
    Iy = convolution(I,Gy)
    print(cv2.imwrite("Iy.jpg", Iy))

    ''' Add Gaussian-Y to Graph '''
    fig.add_subplot(rows, columns, 3)
    plt.title("Convolved with Gaussian-Y")
    plt.imshow(cv2.cvtColor(Iy, cv2.COLOR_BGR2RGB))


    # 5. Convolve Derivative Gaussian Masks

    ''' Convolve Derivative-X with Image-X '''
    Idx = convolution(Ix,Dx)
    print(cv2.imwrite("Idx.jpg", Idx))

    ''' Add Derivative Gaussian-X to Graph '''
    fig.add_subplot(rows, columns, 4)
    plt.title("Convolved with Derivative Gaussian-X")
    plt.imshow(cv2.cvtColor(Idx, cv2.COLOR_BGR2RGB))

    ''' Convolve Derivative-Y with Image-Y '''
    Idy = convolution(Iy,Dy)
    print(cv2.imwrite("Idy.jpg", Idy))

    ''' Add Derivative Gaussian-Y to Graph '''
    fig.add_subplot(rows, columns, 5)
    plt.title("Convolved with Derivative Gaussian-Y")
    plt.imshow(cv2.cvtColor(Idy, cv2.COLOR_BGR2RGB))



    # 6. Calculate Maximums and Supress Non-Maximums

    ''' Get Magnitude of Gradient '''
    mag = magnitude(Idx, Idy)
    mag = (mag / mag.max() * 255).astype(np.uint8)
    print(cv2.imwrite("mag.jpg", mag))

    ''' Add Magnitude of Edges to Graph '''
    fig.add_subplot(rows, columns, 6)
    plt.title("Magnitude of Edges")
    plt.imshow(cv2.cvtColor(mag, cv2.COLOR_BGR2RGB))

    ''' Get Direction of Gradient '''
    dir = direction(Idx, Idy)
    nms = non_max_suppression(mag, dir)
    print(cv2.imwrite("NMS.jpg", nms))

    ''' Add Non-Maximum Suppression to Graph '''
    fig.add_subplot(rows, columns, 7)
    plt.title("Non-Maximum Suppression")
    plt.imshow(cv2.cvtColor(nms, cv2.COLOR_BGR2RGB))


    # 7. Apply Hysteresis Thresholding

    ''' Apply Hysteresis Thresholding '''
    hyThresholding = hysteresisThresholding(nms, low, high)
    print(cv2.imwrite("hyt.jpg", hyThresholding))

    ''' Add Hysteresis Thresholding to Graph '''
    fig.add_subplot(rows, columns, 8)
    plt.title("Hysteresis Thresholding")
    plt.imshow(cv2.cvtColor(hyThresholding, cv2.COLOR_BGR2RGB))

    ''' Show Final Graphs '''
    plt.show()

    return 1


''' Same function as above, but tests std dev values from 1-6'''
def canny_edge_detector_TEST(path):
    # Define Layout of Data Graphs (4x2)
    rows = 2
    columns = 3
    fig = plt.figure(figsize=(30, 7))
    plt.suptitle("Standard Deviation Test: Image #3")


    # Thresholding Bounds
    low = 85
    high = 105

    for i in range (1,7):

        sigma = i

        # 1. Read Image into Matrix
        image = cv2.imread(path,cv2.IMREAD_GRAYSCALE)
        I = np.array(image)


        # 2. Create Gaussian Mask
        Gx,Gy = gaussian_kernel(3,sigma)


        # 3. Create Derivative Gaussian Mask
        Dx,Dy = gaussian_first_derivative_kernel(Gx,Gy)


        # 4. Convolve Gaussian Masks with Base Image
        Ix = convolution(I,Gx)
        print(cv2.imwrite("Ix.jpg", Ix))

        Iy = convolution(I,Gy)
        print(cv2.imwrite("Iy.jpg", Iy))

        # 5. Convolve Derivative Gaussian Masks
        Idx = convolution(Ix,Dx)
        print(cv2.imwrite("Idx.jpg", Idx))

        Idy = convolution(Iy,Dy)
        print(cv2.imwrite("Idy.jpg", Idy))

        # 6. Calculate Maximums and Supress Non-Maximums
        mag = magnitude(Idx, Idy)
        mag = (mag / mag.max() * 255).astype(np.uint8)
        print(cv2.imwrite("mag.jpg", mag))

        dir = direction(Idx, Idy)
        nms = non_max_suppression(mag, dir)
        print(cv2.imwrite("NMS.jpg", nms))

        # 7. Apply Hysteresis Thresholding
        hyThresholding = hysteresisThresholding(nms, low, high)
        print(cv2.imwrite("hyt.jpg", hyThresholding))

        ''' Add Hysteresis Thresholding to Graph '''
        fig.add_subplot(rows, columns, i)
        plt.title("Sigma = " + str(sigma)+".0")
        plt.imshow(cv2.cvtColor(hyThresholding, cv2.COLOR_BGR2RGB))

    plt.show()
    return 1

''' Main Method, runs the Canny Edge Detector '''
if __name__ == '__main__':

    # Grab File Path
    input_file = str(input("Enter the Absolute Path of your image: "))

    # Grab Sigma Value + Run Canny Edge Detector
    # canny_edge_detector_TEST(input_file)
    canny_edge_detector(input_file,float(input("Enter Sigma Value: ")))