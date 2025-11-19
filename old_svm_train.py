import os
import numpy as np
import joblib
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score
from skimage.io import imread
from skimage.filters import threshold_otsu

plate_chars = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
               'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J',
               'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']

def read_training_data(training_data_path):
    features = []
    labels = []

    for char in plate_chars:
        for each in range(10):  # Assuming 10 samples per character
            # Read each image of each character
            image_path = os.path.join(training_data_path, char, char + '_' + str(each) + '.jpg')
            if not os.path.exists(image_path):
                print(f"Missing file: {image_path}")
                continue

            image_details = imread(image_path, as_gray=True)
            # Converts each image to binary
            binary_image = image_details < threshold_otsu(image_details)

            # Flatten the binary image to create a feature vector
            flat_bin_image = binary_image.reshape(-1)
            features.append(flat_bin_image)
            labels.append(char)
    
    if len(features) == 0:
        raise RuntimeError("No training features found. Check your train/ folder structure!")

    return np.array(features), np.array(labels)

def cross_validation(model, num_of_fold, features, labels):
    accuracy_results = cross_val_score(model, features, labels, cv=num_of_fold)
    print("Cross-validation result for ", str(num_of_fold), " -fold")
    print("Accuracy: ", accuracy_results * 100)


current_dir = os.path.dirname(os.path.realpath(__file__))
training_dataset_dir = os.path.join(current_dir, 'train')
X, y = read_training_data(training_dataset_dir)

# The kernel type can be changed to 'linear', 'poly', 'rbf', 'sigmoid'
# The probability is set to True to enable probability estimates
svc_model = SVC(kernel='linear', probability=True)

cross_validation(svc_model, 4, X, y)

# Fitting the model with the entire dataset
svc_model.fit(X, y)

# Use joblib module to persist the model into files. This means that we do not need to train the model every time
save_directory = os.path.join(current_dir, 'models/svc/')
if not os.path.exists(save_directory):
    os.makedirs(save_directory)

joblib.dump(svc_model, save_directory + '/svc.pkl')
print("Model saved in ", save_directory + '/svc.pkl')