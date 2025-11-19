# Connected component analysis module
from skimage import measure
from skimage.measure import regionprops
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import localization

# Gets all connected components from a binary image and connects them
label_image = measure.label(localization.binary_car_image)
fig, (ax1) = plt.subplots(1)
ax1.imshow(localization.gray_car_image, cmap="gray")

# regionprops creates a list of properties for each connected component
for region in regionprops(label_image):
    # If region is too small, probably not a license plate
    if region.area < 50:
        continue
    
    # Draw a red rectangle around the bounding box coordinates
    min_row, min_col, max_row, max_col = region.bbox

    # Draw a red rectangle around those areas
    rectBorder = patches.Rectangle((min_col, min_row), max_col - min_col, max_row - min_row,
                                    edgecolor="red", linewidth=2, fill=False)
    ax1.add_patch(rectBorder)

plt.show()