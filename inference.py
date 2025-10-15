import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import os
import pandas as pd
from tqdm import tqdm

MODEL_PATH = 'retrained_model_epoch_1_acc_75.67.pth'
TEST_PATH = './test'
OUTPUT_CSV = 'predictions.csv'
EMOTION_CATEGORIES = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

def load_model(model_path, device):
    model = models.densenet121(weights=None)
    model.classifier = nn.Linear(model.classifier.in_features, 7)
    
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    return model

def get_transforms():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

def predict_image(model, image_path, transform, device):
    image = Image.open(image_path)
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(image_tensor)
        predicted_class = torch.argmax(outputs, dim=1).item()
    
    return EMOTION_CATEGORIES[predicted_class]

def main():
    print("Loading model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = load_model(MODEL_PATH, device)
    transform = get_transforms()
    
    print("Getting image files...")
    image_files = [f for f in sorted(os.listdir(TEST_PATH)) 
                   if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    print(f"Found {len(image_files)} images to process")
    
    print("Processing images...")
    results = []
    for filename in tqdm(image_files, desc="Predicting emotions"):
        image_path = os.path.join(TEST_PATH, filename)
        emotion = predict_image(model, image_path, transform, device)
        results.append({'id': filename, 'emotion': emotion})
    
    print("Saving results...")
    df = pd.DataFrame(results)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Predictions saved to {OUTPUT_CSV}")
    print(f"Processed {len(results)} images")

if __name__ == '__main__':
    main()
