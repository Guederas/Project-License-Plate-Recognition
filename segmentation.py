# Character segmentation module
import numpy as np
from skimage.transform import resize
from skimage import measure
from skimage.measure import regionprops
from skimage.morphology import opening, square
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from cca import find_plate_candidates

def segment_characters(image_path, show=False):
    """ Segment individual characters from the detected license plate
        
    Args:
        image_path (str): path to image file
        show (bool): whether to display or not intermediate image

    Returns:
        tuple: ()
    """   
    
    # Detect possible plates
    plate_like_objects, _ = find_plate_candidates(image_path, show=False)

    if not plate_like_objects:
        print("[Warning] No License Plate Recognized")
        return [], []

    # The image I am testing with only detected one rectangle (the license plate)
    # For now, assume plate_like_objects[0] contains the binary image of the detected license plate
    license_plate = np.invert(plate_like_objects[0])

    # Later (when testing with multiple possible plates),
    # we can add a lambda function to detect the best possible plate from plate_like_objects
    #best_plate = max(plate_like_objects, key=lambda x: x.shape[1])
    # The line above will pick the widest detected object (likely a liscense plate)

    # [TESTING] Focus only on lower part of the plate (might need to be changed based on image)
    height = license_plate.shape[0]
    license_plate = license_plate[int(height * 0.33):, :]

    # [TESTING] Remove Noice from Plate (tiny dots) and connect broken strokes
    license_plate = opening(license_plate, square(2))

    # Label connected regions in the binary plate
    labelled_plate = measure.label(license_plate)

    if show:
        fig, ax = plt.subplots(1)
        ax.imshow(license_plate, cmap="gray")

    # Define character dimension threshold (relative to plate size, might need change depending where the plate is from)
    min_height = 0.3 * license_plate.shape[0]
    max_height = 1.0 * license_plate.shape[0]
    min_width = 0.01 * license_plate.shape[1]
    max_width = 0.3 * license_plate.shape[1]

    characters = []
    column_list = []

    # Extract character-like regions (similar process to cca.py)
    for regions in regionprops(labelled_plate):
        y0, x0, y1, x1 = regions.bbox
        region_height = y1 - y0
        region_width = x1 - x0
        aspect_ratio = region_height / (region_width + 1e-5)

        # DEBUG PRINT (DELETE LATER)
        print(f"Region h={region_height}, w={region_width}, ratio={aspect_ratio:.2f}")
        
        # Character size filtering (play around with aspect ratio)
        if (min_height < region_height < max_height and
            min_width < region_width < max_width and
            1.5 < aspect_ratio < 10.0):
            print("Detected something....") # DEBUG PRINT (DELETE LATER)
            roi = license_plate[y0:y1, x0:x1]

            # Resize character region to 28x28 pixels (better compatibility with PyTorch)
            resized_char = resize(roi, (28, 28))
            characters.append(resized_char)
            # Store the x-coordinate for sorting later
            column_list.append(x0)

            if show:
                # Draw red bordered rectangle around characters
                rect_border = patches.Rectangle((x0, y0), x1 - x0, y1 - y0, 
                                                edgecolor="red", linewidth=2, fill=False)
                ax.add_patch(rect_border)

    if show:
        ax.set_title("Detected Characters")
        plt.show()

    print(f"Detected {len(characters)} character(s).")
    
    return characters, column_list


# Test usage
if __name__ == "__main__":
    chars, cols = segment_characters("images/car.jpg", show=True)