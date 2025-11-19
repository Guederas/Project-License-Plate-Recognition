# This is the program to recognize where the plate is

from skimage.io import imread
from skimage.filters import threshold_otsu
import matplotlib.pyplot as plt

# Localize the license plate in the given image
def localize_plate(image_path, show=False):
    """ Localize the license plate in the given image

    Args:
        image_path (str): path to the image file
        show (bool): whether to display intermediate images or not

    Returns:
        tuple: (gray_car_image, binary_car_image)
    """
    car_image = imread(image_path, as_gray=True)

    # The next line is not compulsory, however, a gray scale pixel
    # in skimage ranges between 0 and 1. Multiplying it by 255
    # will give us a range between 0 and 255 (something we can work better with)
    gray_car_image = car_image * 255
    threshold_value = threshold_otsu(gray_car_image)
    binary_car_image = gray_car_image > threshold_value
    
    if show:
        _, (ax1, ax2) = plt.subplots(1, 2)
        ax1.imshow(gray_car_image, cmap='gray')
        ax1.set_title('Grayscale Image')
        ax2.imshow(binary_car_image, cmap='gray')
        ax2.set_title('Binary Image')
        plt.show()

    return gray_car_image, binary_car_image