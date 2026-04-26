import os
import numpy as np
import pandas as pd
import cv2
from PIL import Image

def generate_mock_data(num_samples=500, img_size=(224, 224)):
    base_dir = "dataset"
    img_dir = os.path.join(base_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    
    fertility_levels = ["Low", "Medium", "High"]
    crops = ["Rice", "Wheat", "Cotton", "Corn", "Sugarcane"]
    
    data = []
    
    for i in range(num_samples):
        # Generate a random soil-like image
        # Soil colors: mostly brown/dark variations
        base_color = np.random.randint(50, 150, size=3)
        img = np.ones((img_size[0], img_size[1], 3), dtype=np.uint8) * base_color
        # Add some noise to make it look like texture
        noise = np.random.randint(-30, 30, size=(img_size[0], img_size[1], 3), dtype=np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        img_name = f"soil_{i:04d}.jpg"
        img_path = os.path.join(img_dir, img_name)
        cv2.imwrite(img_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        
        # Generate numerical features
        ph = np.round(np.random.uniform(4.5, 8.5), 2)
        moisture = np.round(np.random.uniform(10.0, 60.0), 2)
        n = np.random.randint(20, 150)
        p = np.random.randint(10, 100)
        k = np.random.randint(10, 100)
        temperature = np.round(np.random.uniform(15.0, 40.0), 2)
        rainfall = np.round(np.random.uniform(50.0, 300.0), 2)
        
        # Generate labels (randomly for mock, though in reality they correlate)
        fertility = np.random.choice(fertility_levels)
        crop = np.random.choice(crops)
        
        data.append({
            "image_path": f"images/{img_name}",
            "pH": ph,
            "Moisture": moisture,
            "N": n,
            "P": p,
            "K": k,
            "Temperature": temperature,
            "Rainfall": rainfall,
            "Fertility": fertility,
            "Crop": crop
        })
        
    df = pd.DataFrame(data)
    csv_path = os.path.join(base_dir, "soil_data.csv")
    df.to_csv(csv_path, index=False)
    print(f"Mock data generated successfully in '{base_dir}' directory with {num_samples} samples.")

if __name__ == "__main__":
    generate_mock_data()
