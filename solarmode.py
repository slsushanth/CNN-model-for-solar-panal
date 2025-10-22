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

img_height = 244
img_width = 244
train_ds = tf.keras.utils.image_dataset_from_directory(
  'archive/Faulty_solar_panel',   # Your local dataset path
  validation_split=0.2,
  subset='training',
  image_size=(img_height, img_width),
  batch_size=32,
  seed=42,
  shuffle=True)

val_ds = tf.keras.utils.image_dataset_from_directory(
  'archive/Faulty_solar_panel',  # Your local dataset path
  validation_split=0.2,
  subset='validation',
  image_size=(img_height, img_width),
  batch_size=32,
  seed=42,
  shuffle=True)

class_names = train_ds.class_names
print(class_names)
train_ds

plt.figure(figsize=(15, 15))
for images, labels in train_ds.take(1):
    for i in range(25):
        ax = plt.subplot(5, 5, i + 1)
        plt.imshow(images[i].numpy().astype("uint8"))
        plt.title(class_names[labels[i]])
        plt.axis("off")

base_model = tf.keras.applications.VGG16(
    include_top=False,
    weights='imagenet',
    input_shape=(img_height, img_width, 3)
)
base_model.trainable = False

inputs = tf.keras.Input(shape=(img_height, img_width, 3))
x = tf.keras.applications.vgg16.preprocess_input(inputs)
x = base_model(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.3)(x)
outputs = tf.keras.layers.Dense(6)(x)  # 6 classes: Bird-drop, Clean, Dusty, Electrical-damage, Physical-Damage, Snow-Covered
model = tf.keras.Model(inputs, outputs)

model.summary()


# Model visualization (commented out due to Graphviz dependency)
# from tensorflow.keras.utils import plot_model
# plot_model(model, to_file='cnn_plot.png', show_shapes=True, show_layer_names=True)

# import visualkeras
# visualkeras.layered_view(model,legend=True,spacing=50,background_fill = 'white')

model.compile(optimizer=tf.keras.optimizers.Adam(0.001),
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])

epoch = 15
model.fit(train_ds, validation_data=val_ds, epochs=epoch,
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            min_delta=1e-2,
            patience=3,
            verbose=1,
            restore_best_weights=True
        )
    ]
)
# fine tuning
base_model.trainable = True
for layer in base_model.layers[:14]:
    layer.trainable = False
model.summary()

model.compile(optimizer=tf.keras.optimizers.Adam(0.0001),
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])

epoch = 15
history = model.fit(train_ds, validation_data=val_ds, epochs=epoch,
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            min_delta=1e-2,
            patience=3,
            verbose=1,
        )
    ]
)

get_ac = history.history['accuracy']
get_los = history.history['loss']
val_acc = history.history['val_accuracy']
val_loss = history.history['val_loss']

epochs = range(len(get_ac))
plt.plot(epochs, get_ac, 'g', label='Accuracy of Training data')
plt.plot(epochs, get_los, 'r', label='Loss of Training data')
plt.title('Training data accuracy and loss')
plt.legend(loc=0)
plt.figure()

plt.plot(epochs, get_ac, 'g', label='Accuracy of Training Data')
plt.plot(epochs, val_acc, 'r', label='Accuracy of Validation Data')
plt.title('Training and Validation Accuracy')
plt.legend(loc=0)
plt.figure()

plt.plot(epochs, get_los, 'g', label='Loss of Training Data')
plt.plot(epochs, val_loss, 'r', label='Loss of Validation Data')
plt.title('Training and Validation Loss')
plt.legend(loc=0)
plt.figure()
plt.show()



loss, accuracy = model.evaluate(val_ds)

plt.figure(figsize=(20, 20))
for images, labels in val_ds.take(1):
    for i in range(16):
        ax = plt.subplot(4, 4, i + 1)
        plt.imshow(images[i].numpy().astype("uint8"))
        predictions = model.predict(tf.expand_dims(images[i], 0))
        score = tf.nn.softmax(predictions[0])
        if(class_names[labels[i]]==class_names[np.argmax(score)]):
            plt.title("Actual: "+class_names[labels[i]])
            plt.ylabel("Predicted: "+class_names[np.argmax(score)],fontdict={'color':'green'})

        else:
            plt.title("Actual: "+class_names[labels[i]])
            plt.ylabel("Predicted: "+class_names[np.argmax(score)],fontdict={'color':'red'})
        plt.gca().axes.yaxis.set_ticklabels([])
        plt.gca().axes.xaxis.set_ticklabels([])

# Save the trained model
model.save('solar_panel_detector.h5')
print("Model saved successfully!")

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
        predictions = model.predict(img_array)
        score = tf.nn.softmax(predictions[0])
        
        # Get the predicted class and confidence
        predicted_class = class_names[np.argmax(score)]
        confidence = 100 * np.max(score)
        
        # Display the image with prediction
        plt.figure(figsize=(10, 8))
        plt.imshow(img)
        plt.axis('off')
        
        # Color code based on cleanliness
        if 'clean' in predicted_class.lower() or 'good' in predicted_class.lower():
            title_color = 'green'
            status = "✓ CLEAN"
        else:
            title_color = 'red'
            status = "✗ NEEDS CLEANING"
        
        plt.title(f'{status}\nPrediction: {predicted_class}\nConfidence: {confidence:.2f}%', 
                 fontsize=16, fontweight='bold', color=title_color, pad=20)
        plt.tight_layout()
        plt.show()
        
        return predicted_class, confidence
    
    except Exception as e:
        print(f"Error processing image: {str(e)}")
        return None, None

# Function to predict multiple images
def predict_multiple_images(image_paths):
    """
    Predict solar panel status for multiple images
    
    Parameters:
    image_paths: list - List of image file paths
    """
    results = []
    num_images = len(image_paths)
    cols = min(3, num_images)
    rows = (num_images + cols - 1) // cols
    
    plt.figure(figsize=(15, 5*rows))
    
    for idx, image_path in enumerate(image_paths):
        try:
            # Load and preprocess the image
            img = tf.keras.utils.load_img(image_path, target_size=(img_height, img_width))
            img_array = tf.keras.utils.img_to_array(img)
            img_array = tf.expand_dims(img_array, 0)
            
            # Make prediction
            predictions = model.predict(img_array, verbose=0)
            score = tf.nn.softmax(predictions[0])
            
            predicted_class = class_names[np.argmax(score)]
            confidence = 100 * np.max(score)
            
            # Plot
            ax = plt.subplot(rows, cols, idx + 1)
            plt.imshow(img)
            plt.axis('off')
            
            if 'clean' in predicted_class.lower() or 'good' in predicted_class.lower():
                title_color = 'green'
            else:
                title_color = 'red'
            
            plt.title(f'{predicted_class}\n{confidence:.2f}%', 
                     fontsize=12, fontweight='bold', color=title_color)
            
            results.append({
                'image': image_path,
                'prediction': predicted_class,
                'confidence': confidence
            })
            
        except Exception as e:
            print(f"Error processing {image_path}: {str(e)}")
    
    plt.tight_layout()
    plt.show()
    
    return results

# Example usage:
# For single image prediction:
# predicted_class, confidence = predict_solar_panel_status('path/to/your/image.jpg')
# print(f"Prediction: {predicted_class}, Confidence: {confidence:.2f}%")

# For multiple images:
# image_list = ['image1.jpg', 'image2.jpg', 'image3.jpg']
# results = predict_multiple_images(image_list)

# Interactive upload using file dialog (works in local environment)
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
print("SOLAR PANEL DETECTION MODEL - READY!")
print("="*60)
print("\nAvailable Functions:")
print("1. predict_solar_panel_status('path/to/image.jpg')")
print("   - Predict single image and display result")
print("\n2. predict_multiple_images(['img1.jpg', 'img2.jpg'])")
print("   - Predict multiple images at once")
print("\n3. upload_and_predict()")
print("   - Open file dialog to select and predict image")
print("="*60)