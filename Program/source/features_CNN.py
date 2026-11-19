import cv2
import numpy as np
import torch
import torchvision.models as models
import torchvision.transforms as transforms

from project_paths import MODEL_WEIGHTS_PATH

print("[System] is loading ResNet18 deep learning model...")
if not MODEL_WEIGHTS_PATH.is_file():
    raise FileNotFoundError(
        f"Bundled ResNet18 weights were not found: {MODEL_WEIGHTS_PATH}"
    )

resnet = models.resnet18(weights=None)
state_dict = torch.load(MODEL_WEIGHTS_PATH, map_location="cpu", weights_only=True)
resnet.load_state_dict(state_dict)

feature_extractor = torch.nn.Sequential(*list(resnet.children())[:-1])
feature_extractor.eval()

preprocess = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def extract_dl_features(img_bgr):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    
    input_tensor = preprocess(img_rgb)
    input_batch = input_tensor.unsqueeze(0)
    
    with torch.no_grad():
        output = feature_extractor(input_batch)
        
    return output.flatten().numpy()

def extract_features(img_bgr):
    if img_bgr is None:
        return None
        
    return {'dl_feature': extract_dl_features(img_bgr)}
