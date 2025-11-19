# Prediction module
import os
import torch
import torch.nn as nn
from torchvision import transforms
import numpy as np
from segmentation import segment_characters

# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_path = os.path.join("models/cnn", "model.pth")

checkpoint = torch.load(model_path, map_location=device)

# Rebuild model (same as train_cnn.py, using checkpoint instead)
class LicensePlateCNN(nn.Module):
    def __init__(self, num_classes):
        super(LicensePlateCNN, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.fc_layers = nn.Sequential(
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, len(checkpoint['class_to_idx']))
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        x = self.fc_layers(x)
        return x
    
model = LicensePlateCNN(len(checkpoint['class_to_idx']))
model.load_state_dict(checkpoint['model_state_dict'])
model = model.to(device)
model.eval()

# Inverse class mapping
idx_to_class = {v: k for k, v in checkpoint['class_to_idx'].items()}

# Image preprocessing
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# Segment characters (select path to desired car image)
characters, column_list = segment_characters('images/car.jpg', show=True)

if not characters:
    print("No characters found.")
    exit()

predicted_chars = []
for char_img in characters:
    # Convert numpy image to tensor
    img_tensor = transform(char_img).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(img_tensor)
        _, pred = torch.max(output, 1)
        predicted_chars.append(idx_to_class[pred.item()])

# Reorder characters by column position
sorted_chars = [x for _, x in sorted(zip(column_list, predicted_chars))]
license_plate = ''.join(sorted_chars)

print(f"Predicted License Plate: {license_plate}")