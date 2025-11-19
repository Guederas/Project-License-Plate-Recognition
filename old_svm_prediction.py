import os
import segmentation
import joblib

# Load the pre-trained SVC model
current_dir = os.path.dirname(os.path.realpath(__file__))
model_dir = os.path.join(current_dir, 'models/svc/svc.pkl')
model = joblib.load(model_dir)

classification_result = []
# Iterate through each segmented character
for each_character in segmentation.characters:
    # Convert it to a 1D array
    each_character = each_character.reshape(1, -1).astype(float)
    # Predict the character using the pre-trained model
    result = model.predict(each_character)
    classification_result.append(result)

print(classification_result)

# Combine the list of arrays into a single string
plate_string = ''
for char in classification_result:
    plate_string += char[0]

print("License Plate Number is: ", plate_string)

# It is possible that the characters are wrongly ordered due to segmentation
# The column_list in segmentation.py holds the x_coordinates of each character
# We can use it to sort the characters based on their position
column_list_copy = segmentation.column_list[:]
segmentation.column_list.sort()
rightplate_string = ''
for x_coordinate in segmentation.column_list:
    rightplate_string += plate_string[column_list_copy.index(x_coordinate)]

print("Correctly ordered License Plate Number is: ", rightplate_string)