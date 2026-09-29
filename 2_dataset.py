import os
import cv2
from glob import glob

CATEGORY_MAPPING = {
    0: 'African',
    1: 'Beach',
    2: 'Building',
    3: 'Bus',
    4: 'Dinosaur',
    5: 'Elephant',
    6: 'Flower',
    7: 'Horse',
    8: 'Mountain',
    9: 'Dish'
}


def get_label_by_filename(filename):
    try:
        image_id = int(filename.split('.')[0])
        
        category_index = image_id // 100
        
        return CATEGORY_MAPPING.get(category_index, "Unknown")
    
    except ValueError:
        return "Unknown"


def load_database(database_dir="image.orig"):

    dataset = []
    
    image_paths = glob(os.path.join(database_dir, "*.jpg"))
    
    print(f"[Dataset] is scanning {database_dir}. {len(image_paths)} images are founded...")
    
    for path in image_paths:
        filename = os.path.basename(path)
        
        label = get_label_by_filename(filename)
        
        img_data = cv2.imread(path)
        
        if img_data is None:
            print(f"[Warning] Failed to read image: {path}")
            continue
            
        data_item = {
            'filename': filename,
            'path': path,
            'label': label,
            'img_data': img_data
        }
        dataset.append(data_item)
        
    dataset = sorted(dataset, key=lambda x: int(x['filename'].split('.')[0]))
    
    print(f"[Dataset] is loaded successfully. {len(dataset)} images are loaded.")
    return dataset

if __name__ == "__main__":
    test_files = ["45.jpg", "150.jpg", "899.jpg", "901.jpg"]
    print("--- Testing the tag parsing logic. ---")
    for f in test_files:
        print(f"The category of the file {f} has been determined as: {get_label_by_filename(f)}")