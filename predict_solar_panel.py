#import necessary modules
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# Load the trained model
print("Loading the trained model...")
model = tf.keras.models.load_model('solar_panel_detector.h5')
print("Model loaded successfully!")

# Get image dimensions (should match training dimensions)
img_height = 244
img_width = 244

# Load class names (you'll need to get these from your training data)
# For now, we'll try to infer them or you can manually set them
# class_names = ['clean', 'dirty', 'broken', etc.]  # Update based on your dataset

def predict_solar_panel_status(image_path, class_names):
    """
    Predict whether a solar panel is clean or not from an uploaded image
    
    Parameters:
    image_path: str - Path to the image file
    class_names: list - List of class names from training
    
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

def upload_and_predict(class_names):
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
            predicted_class, confidence = predict_solar_panel_status(file_path, class_names)
            if predicted_class:
                print(f"\nPrediction: {predicted_class}")
                print(f"Confidence: {confidence:.2f}%")
                return predicted_class, confidence
        else:
            print("No file selected")
            return None, None
            
    except ImportError:
        print("tkinter not available. Please use predict_solar_panel_status() with image path directly.")
        return None, None

if __name__ == "__main__":
    print("\n" + "="*60)
    print("SOLAR PANEL DETECTION - PREDICTION TOOL")
    print("="*60)
    
    # You need to set your class names here based on your training data
    # Example: class_names = ['Clean', 'Dirty', 'Broken', 'Bird_drop', etc.]
    class_names = []  # UPDATE THIS WITH YOUR ACTUAL CLASS NAMES
    
    if not class_names:
        print("\n⚠️  WARNING: Please update the 'class_names' list with your actual class names")
        print("Example: class_names = ['Clean', 'Dirty', 'Broken', 'Bird_drop']")
        print("\nYou can find the class names by checking your dataset folder structure")
        print("or by loading them from the trained model metadata.\n")
        
    print("\nUsage Options:")
    print("1. Use file dialog: upload_and_predict(class_names)")
    print("2. Direct path: predict_solar_panel_status('image.jpg', class_names)")
    print("\nExample:")
    print(">>> predicted_class, confidence = predict_solar_panel_status('solar_panel.jpg', class_names)")
    print("="*60 + "\n")
    
    # Uncomment the line below to use interactive file upload
    # upload_and_predict(class_names)

