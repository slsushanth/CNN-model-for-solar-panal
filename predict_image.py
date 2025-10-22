"""
Simple Solar Panel Image Prediction Script
Upload any solar panel image and get instant prediction!
"""

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import os

def predict_solar_panel(image_path):
    """
    Predict if a solar panel is clean or needs attention
    
    Parameters:
    image_path: str - Path to the solar panel image
    
    Returns:
    prediction: str - The predicted condition
    confidence: float - Confidence percentage
    """
    
    # Check if model exists
    model_file = 'solar_panel_detector_fast.h5'
    if not os.path.exists(model_file):
        print("❌ Model not found! Please wait for training to complete.")
        print("Run: python check_fast_training.py")
        return None, None
    
    try:
        # Load the trained model
        print("Loading trained model...")
        model = tf.keras.models.load_model(model_file)
        
        # Class names (same as training)
        class_names = ['Bird-drop', 'Clean', 'Dusty', 'Electrical-damage', 'Physical-Damage', 'Snow-Covered']
        
        # Load and preprocess the image
        print(f"Processing image: {image_path}")
        img = tf.keras.utils.load_img(image_path, target_size=(224, 224))
        img_array = tf.keras.utils.img_to_array(img)
        img_array = tf.expand_dims(img_array, 0)
        
        # Make prediction
        predictions = model.predict(img_array, verbose=0)
        score = tf.nn.softmax(predictions[0])
        
        # Get results
        predicted_class = class_names[np.argmax(score)]
        confidence = 100 * np.max(score)
        
        # Display results
        plt.figure(figsize=(10, 6))
        
        # Show image
        plt.subplot(1, 2, 1)
        plt.imshow(img)
        plt.axis('off')
        plt.title('Your Solar Panel Image', fontsize=14)
        
        # Show prediction
        plt.subplot(1, 2, 2)
        plt.axis('off')
        
        # Color code based on condition
        if predicted_class == 'Clean':
            color = 'green'
            status = "✅ CLEAN"
            message = "Your solar panel is in good condition!"
        else:
            color = 'red'
            status = "⚠️ NEEDS ATTENTION"
            message = f"Condition: {predicted_class}"
        
        plt.text(0.5, 0.7, status, ha='center', va='center', 
                fontsize=20, fontweight='bold', color=color,
                bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray"))
        
        plt.text(0.5, 0.5, f"Prediction: {predicted_class}", 
                ha='center', va='center', fontsize=16)
        
        plt.text(0.5, 0.3, f"Confidence: {confidence:.1f}%", 
                ha='center', va='center', fontsize=14)
        
        plt.text(0.5, 0.1, message, ha='center', va='center', 
                fontsize=12, style='italic')
        
        plt.tight_layout()
        plt.show()
        
        # Print results
        print(f"\n🎯 PREDICTION RESULTS:")
        print(f"Condition: {predicted_class}")
        print(f"Confidence: {confidence:.1f}%")
        print(f"Status: {status}")
        
        return predicted_class, confidence
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return None, None

def upload_and_predict():
    """
    Interactive file upload for prediction
    """
    try:
        from tkinter import Tk, filedialog
        
        print("📁 Select a solar panel image to analyze...")
        root = Tk()
        root.withdraw()  # Hide the main window
        
        file_path = filedialog.askopenfilename(
            title="Select Solar Panel Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")]
        )
        
        if file_path:
            print(f"Selected: {file_path}")
            return predict_solar_panel(file_path)
        else:
            print("No file selected")
            return None, None
            
    except ImportError:
        print("❌ tkinter not available. Please provide image path directly.")
        return None, None

def main():
    """
    Main function to run predictions
    """
    print("🔍 Solar Panel Detection System")
    print("=" * 40)
    
    # Check if model is ready
    if not os.path.exists('solar_panel_detector_fast.h5'):
        print("⏳ Model not ready yet. Training in progress...")
        print("Run: python check_fast_training.py")
        return
    
    print("✅ Model ready! Choose an option:")
    print("1. Upload image interactively")
    print("2. Provide image path")
    print("3. Exit")
    
    choice = input("\nEnter choice (1-3): ").strip()
    
    if choice == '1':
        upload_and_predict()
    elif choice == '2':
        image_path = input("Enter image path: ").strip()
        if image_path:
            predict_solar_panel(image_path)
    elif choice == '3':
        print("Goodbye!")
    else:
        print("Invalid choice!")

if __name__ == "__main__":
    main()
