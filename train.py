import os
import tensorflow as tf
from dataset_loader import prepare_data
from model_architecture import build_multimodal_model

def train():
    os.makedirs("models", exist_ok=True)
    
    print("Preparing data...")
    train_ds, val_ds, n_features, n_fertility, n_crops = prepare_data()
    
    print("Building model...")
    model = build_multimodal_model(
        num_numerical_features=n_features,
        num_fertility_classes=n_fertility,
        num_crop_classes=n_crops
    )
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss={
            "fertility_output": "sparse_categorical_crossentropy",
            "crop_output": "sparse_categorical_crossentropy"
        },
        metrics={
            "fertility_output": ["accuracy"],
            "crop_output": ["accuracy"]
        }
    )
    
    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join("models", "soil_model_best.keras"), 
            save_best_only=True
        )
    ]
    
    print("Starting training...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=15,
        callbacks=callbacks
    )
    
    print("Training finished. Saving final model...")
    model.save(os.path.join("models", "soil_model_final.keras"))
    print("Model saved to 'models/' directory.")

if __name__ == "__main__":
    train()
