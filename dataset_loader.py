import os
import tensorflow as tf
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

def load_and_preprocess_image(img_path):
    img = tf.io.read_file(img_path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, IMG_SIZE)
    img = img / 255.0  # Normalize to [0, 1]
    return img

def create_tf_dataset(df, base_dir, feature_cols, batch_size=BATCH_SIZE, augment=False):
    image_paths = [os.path.join(base_dir, path) for path in df['image_path'].values]
    numerical_features = df[feature_cols].values
    
    fertility_labels = df['Fertility_Encoded'].values
    crop_labels = df['Crop_Encoded'].values
    
    def generator():
        for i in range(len(image_paths)):
            yield (image_paths[i], numerical_features[i]), (fertility_labels[i], crop_labels[i])
            
    dataset = tf.data.Dataset.from_generator(
        generator,
        output_signature=(
            (tf.TensorSpec(shape=(), dtype=tf.string), tf.TensorSpec(shape=(len(feature_cols),), dtype=tf.float32)),
            (tf.TensorSpec(shape=(), dtype=tf.int32), tf.TensorSpec(shape=(), dtype=tf.int32))
        )
    )
    
    def process_data(inputs, labels):
        img_path, num_feat = inputs
        fert_label, crop_label = labels
        img = load_and_preprocess_image(img_path)
        return (img, num_feat), (fert_label, crop_label)
        
    dataset = dataset.map(process_data, num_parallel_calls=tf.data.AUTOTUNE)
    if augment:
        def augment_data(inputs, labels):
            img, num_feat = inputs
            img = tf.image.random_flip_left_right(img)
            img = tf.image.random_flip_up_down(img)
            return (img, num_feat), labels
        dataset = dataset.map(augment_data, num_parallel_calls=tf.data.AUTOTUNE)
        
    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return dataset

def prepare_data(csv_path="dataset/soil_data.csv", base_dir="dataset"):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Data file {csv_path} not found. Please run data_generator.py first.")
        
    df = pd.read_csv(csv_path)
    
    # Feature scaling
    feature_cols = ['pH', 'Moisture', 'N', 'P', 'K', 'Temperature', 'Rainfall']
    scaler = StandardScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols])
    
    # Label encoding
    fert_encoder = LabelEncoder()
    crop_encoder = LabelEncoder()
    
    df['Fertility_Encoded'] = fert_encoder.fit_transform(df['Fertility'])
    df['Crop_Encoded'] = crop_encoder.fit_transform(df['Crop'])
    
    # Train-val split
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)
    
    train_dataset = create_tf_dataset(train_df, base_dir, feature_cols, augment=True)
    val_dataset = create_tf_dataset(val_df, base_dir, feature_cols, augment=False)
    
    num_fertility_classes = len(fert_encoder.classes_)
    num_crop_classes = len(crop_encoder.classes_)
    num_numerical_features = len(feature_cols)
    
    # Save encoders to use later in inference
    import pickle
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    with open('fert_encoder.pkl', 'wb') as f:
        pickle.dump(fert_encoder, f)
    with open('crop_encoder.pkl', 'wb') as f:
        pickle.dump(crop_encoder, f)
        
    return train_dataset, val_dataset, num_numerical_features, num_fertility_classes, num_crop_classes

if __name__ == "__main__":
    try:
        train_ds, val_ds, n_f, fert_c, crop_c = prepare_data()
        print("Data pipeline test successful!")
        for (img, num), (fert, crop) in train_ds.take(1):
            print(f"Image shape: {img.shape}")
            print(f"Numerical features shape: {num.shape}")
            print(f"Fertility labels shape: {fert.shape}")
            print(f"Crop labels shape: {crop.shape}")
    except Exception as e:
        print(f"Error: {e}")
