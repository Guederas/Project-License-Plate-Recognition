# Connected component analysis module
from skimage import measure
from skimage.measure import regionprops
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from localization import localize_plate

def find_plate_candidates(image_path, show=False):
    """ Detects and returns possible regions in image that could be a license plate

    Args:
        image_path (str): path to image file
        show (bool): whether to show the intermediate image results

    Returns:
        tuple: (plate_like_objects, plate_objects_coordinates)
    """

    # Load variables for car images
    try:
        gray_car_image, binary_car_image = localize_plate(image_path)
    except FileNotFoundError:
        print(f"[Error] File not found: {image_path}")
        return [], []

    # Gets all connected components from a binary image and connects them
    label_image = measure.label(binary_car_image)

    # Getting an estimate of the maximum and minimum decision that a license plate can be
    plate_dimensions = (0.08*label_image.shape[0], 0.2*label_image.shape[0],
                        0.15*label_image.shape[1], 0.4*label_image.shape[1])
    min_height, max_height, min_width, max_width = plate_dimensions

    plate_objects_coordinates = []
    plate_like_objects = []

    if show:
        _, ax = plt.subplots(1)
        ax.imshow(gray_car_image, cmap="gray")

    # regionprops creates a list of properties for each connected component
    for region in regionprops(label_image):
        # If region is too small, probably not a license plate, skip
        if region.area < 50:
            continue
    
        # Draw a red rectangle around the bounding box coordinates
        min_row, min_col, max_row, max_col = region.bbox
        region_height = max_row - min_row
        region_width = max_col - min_col
    
        # Check if the region is of the right size to be a license plate, typically
        if (region_height >= min_height and region_height <= max_height and
            region_width >= min_width and region_width <= max_width and
            region_width > region_height):

            plate_like_objects.append(binary_car_image[min_row:max_row, min_col:max_col])
            plate_objects_coordinates.append((min_row, min_col, max_row, max_col))

            if show:
                # Draw a red rectangle around those areas
                rectBorder = patches.Rectangle((min_col, min_row), region_width, region_height,
                                        edgecolor="red", linewidth=2, fill=False)
                ax.add_patch(rectBorder)

    if show:
        ax.set_title("Detected License Plate Candidates")
        plt.show()
    
    return plate_like_objects, plate_objects_coordinates

"""
# Test usage (run only when script executed directly)
if __name__ == "__main__":
    plates, coords = find_plate_candidates("images/car.jpg", show=True)
    print(f"Detected {len(plates)} possible plate region(s).")
"""