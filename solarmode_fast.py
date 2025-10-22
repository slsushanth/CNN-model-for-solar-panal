#import all the modules
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
# %matplotlib inline  # Only needed in Jupyter notebooks
import tensorflow as tf
import random
from cv2 import resize
from glob import glob
import warnings
warnings.filterwarnings("ignore")

img_height = 224  # Reduced from 244 for faster processing
img_width = 224   # Reduced from 244 for faster processing

train_ds = tf.keras.utils.image_dataset_from_directory(
  'archive/Faulty_solar_panel',   # Your local dataset path
  validation_split=0.2,
  subset='training',
  image_size=(img_height, img_width),
  batch_size=16,  # Reduced batch size for faster training
  seed=42,
  shuffle=True)

val_ds = tf.keras.utils.image_dataset_from_directory(
  'archive/Faulty_solar_panel',  # Your local dataset path
  validation_split=0.2,
  subset='validation',
  image_size=(img_height, img_width),
  batch_size=16,  # Reduced batch size for faster training
  seed=42,
  shuffle=True)

class_names = train_ds.class_names
print("Classes found:", class_names)
print(f"Training samples: {len(train_ds) * 16}")
print(f"Validation samples: {len(val_ds) * 16}")

# Display sample images (commented out for non-interactive training)
# plt.figure(figsize=(10, 10))
# for images, labels in train_ds.take(1):
#     for i in range(9):  # Show 9 images instead of 25
#         ax = plt.subplot(3, 3, i + 1)
#         plt.imshow(images[i].numpy().astype("uint8"))
#         plt.title(class_names[labels[i]])
#         plt.axis("off")
# plt.show()
print("Sample images loaded successfully!")

# Simplified model - using MobileNetV2 for faster training
base_model = tf.keras.applications.MobileNetV2(
    include_top=False,
    weights='imagenet',
    input_shape=(img_height, img_width, 3)
)
base_model.trainable = False  # Keep frozen for speed

inputs = tf.keras.Input(shape=(img_height, img_width, 3))
x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
x = base_model(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.2)(x)  # Reduced dropout
outputs = tf.keras.layers.Dense(6)(x)  # 6 classes
model = tf.keras.Model(inputs, outputs)

model.summary()

model.compile(optimizer=tf.keras.optimizers.Adam(0.001),
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])

# FAST TRAINING - Only 5 epochs instead of 15
print("Starting FAST training (5 epochs)...")
epoch = 5
history = model.fit(train_ds, validation_data=val_ds, epochs=epoch,
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            min_delta=1e-2,
            patience=2,  # Reduced patience
            verbose=1,
            restore_best_weights=True
        )
    ]
)

# Save the trained model
model.save('solar_panel_detector_fast.h5')
print("Fast model saved successfully!")

# Plot training results
get_ac = history.history['accuracy']
get_los = history.history['loss']
val_acc = history.history['val_accuracy']
val_loss = history.history['val_loss']

epochs = range(len(get_ac))
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.plot(epochs, get_ac, 'g', label='Training Accuracy')
plt.plot(epochs, val_acc, 'r', label='Validation Accuracy')
plt.title('Training and Validation Accuracy')
plt.legend()

plt.subplot(1, 3, 2)
plt.plot(epochs, get_los, 'g', label='Training Loss')
plt.plot(epochs, val_loss, 'r', label='Validation Loss')
plt.title('Training and Validation Loss')
plt.legend()

plt.subplot(1, 3, 3)
# Show final accuracy
final_acc = val_acc[-1] if val_acc else 0
plt.text(0.5, 0.5, f'Final Validation\nAccuracy: {final_acc:.2%}', 
         ha='center', va='center', fontsize=16, 
         bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue"))
plt.title('Final Results')
plt.axis('off')

plt.tight_layout()
plt.savefig('training_results.png')  # Save instead of showing
print("Training results saved as 'training_results.png'")

# Evaluate model
loss, accuracy = model.evaluate(val_ds)
print(f"\nFinal Validation Accuracy: {accuracy:.2%}")

# Show predictions on validation set
plt.figure(figsize=(12, 12))
for images, labels in val_ds.take(1):
    for i in range(9):  # Show 9 predictions
        ax = plt.subplot(3, 3, i + 1)
        plt.imshow(images[i].numpy().astype("uint8"))
        predictions = model.predict(tf.expand_dims(images[i], 0), verbose=0)
        score = tf.nn.softmax(predictions[0])
        predicted_class = class_names[np.argmax(score)]
        confidence = 100 * np.max(score)
        
        if(class_names[labels[i]] == predicted_class):
            plt.title(f"✓ {predicted_class}\n{confidence:.1f}%", color='green')
        else:
            plt.title(f"✗ {predicted_class}\n{confidence:.1f}%", color='red')
        plt.axis("off")
plt.tight_layout()
plt.savefig('validation_predictions.png')  # Save instead of showing
print("Validation predictions saved as 'validation_predictions.png'")

# Function to predict if a solar panel is clean or not from a single image
def predict_solar_panel_status(image_path):
    """
    Predict whether a solar panel is clean or not from an uploaded image
    
    Parameters:
    image_path: str - Path to the image file
    
    Returns:
    prediction: str - The predicted class name
    confidence: float - Confidence percentage of the prediction
    """
    try:
        # Load and preprocess the image
        img = tf.keras.utils.load_img(image_path, target_size=(img_height, img_width))
        img_array = tf.keras.utils.img_to_array(img)
        img_array = tf.expand_dims(img_array, 0)  # Create batch dimension
        
        # Make prediction
        predictions = model.predict(img_array, verbose=0)
        score = tf.nn.softmax(predictions[0])
        
        # Get the predicted class and confidence
        predicted_class = class_names[np.argmax(score)]
        confidence = 100 * np.max(score)
        
        # Display the image with prediction
        plt.figure(figsize=(8, 6))
        plt.imshow(img)
        plt.axis('off')
        
        # Color code based on cleanliness
        if 'clean' in predicted_class.lower():
            title_color = 'green'
            status = "✓ CLEAN"
        else:
            title_color = 'red'
            status = "✗ NEEDS ATTENTION"
        
        plt.title(f'{status}\nPrediction: {predicted_class}\nConfidence: {confidence:.2f}%', 
                 fontsize=14, fontweight='bold', color=title_color, pad=20)
        plt.tight_layout()
        plt.show()
        
        return predicted_class, confidence
    
    except Exception as e:
        print(f"Error processing image: {str(e)}")
        return None, None

# Interactive upload using file dialog
def upload_and_predict():
    """
    Opens a file dialog to select and predict solar panel image
    """
    try:
        from tkinter import Tk, filedialog
        root = Tk()
        root.withdraw()  # Hide the main window
        
        file_path = filedialog.askopenfilename(
            title="Select Solar Panel Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")]
        )
        
        if file_path:
            print(f"Selected image: {file_path}")
            predicted_class, confidence = predict_solar_panel_status(file_path)
            if predicted_class:
                print(f"\nPrediction: {predicted_class}")
                print(f"Confidence: {confidence:.2f}%")
        else:
            print("No file selected")
            
    except ImportError:
        print("tkinter not available. Please use predict_solar_panel_status() with image path directly.")

print("\n" + "="*60)
print("FAST SOLAR PANEL DETECTION MODEL - READY!")
print("="*60)
print("\nAvailable Functions:")
print("1. predict_solar_panel_status('path/to/image.jpg')")
print("   - Predict single image and display result")
print("\n2. upload_and_predict()")
print("   - Open file dialog to select and predict image")
print("="*60)
