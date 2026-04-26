import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, Input, Concatenate
from tensorflow.keras.models import Model

def build_multimodal_model(
    img_shape=(224, 224, 3), 
    num_numerical_features=7, 
    num_fertility_classes=3, 
    num_crop_classes=5
):
    # Image Branch
    image_input = Input(shape=img_shape, name="image_input")
    
    # Use MobileNetV2 for feature extraction
    base_model = MobileNetV2(
        weights="imagenet", 
        include_top=False, 
        input_tensor=image_input
    )
    # Freeze the base model
    base_model.trainable = False
    
    x_img = base_model.output
    x_img = GlobalAveragePooling2D()(x_img)
    x_img = Dropout(0.2)(x_img)
    img_embedding = Dense(128, activation="relu")(x_img)

    # Numerical Branch
    numerical_input = Input(shape=(num_numerical_features,), name="numerical_input")
    x_num = Dense(64, activation="relu")(numerical_input)
    x_num = Dropout(0.2)(x_num)
    num_embedding = Dense(32, activation="relu")(x_num)
    
    # Fusion Layer
    concatenated = Concatenate()([img_embedding, num_embedding])
    x = Dense(128, activation="relu")(concatenated)
    x = Dropout(0.3)(x)
    
    # Output Branches
    fertility_output = Dense(num_fertility_classes, activation="softmax", name="fertility_output")(x)
    crop_output = Dense(num_crop_classes, activation="softmax", name="crop_output")(x)
    
    # Build Model
    model = Model(
        inputs=[image_input, numerical_input], 
        outputs=[fertility_output, crop_output]
    )
    
    return model

if __name__ == "__main__":
    model = build_multimodal_model()
    model.summary()
