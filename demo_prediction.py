"""
Demo script showing how to use the solar panel prediction features
Run this AFTER training is complete (when solar_panel_detector.h5 exists)
"""

import os
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

def check_training_status():
    """Check if training is complete"""
    if os.path.exists('solar_panel_detector.h5'):
        print("✅ Training Complete! Model saved as 'solar_panel_detector.h5'")
        return True
    else:
        print("⏳ Training in progress... Model not yet saved.")
        return False

def demo_prediction_features():
    """Demo the prediction features"""
    print("\n" + "="*60)
    print("SOLAR PANEL DETECTION - PREDICTION FEATURES DEMO")
    print("="*60)
    
    if not check_training_status():
        print("\nPlease wait for training to complete first!")
        print("Training is running in the background...")
        return
    
    print("\n🎉 Your model is ready! Here's how to use it:")
    
    print("\n1. PREDICT SINGLE IMAGE:")
    print("   predicted_class, confidence = predict_solar_panel_status('image.jpg')")
    print("   # Shows: 'Clean' or 'Dirty' with confidence %")
    
    print("\n2. INTERACTIVE UPLOAD:")
    print("   upload_and_predict()")
    print("   # Opens file dialog to select image")
    
    print("\n3. BATCH PREDICTION:")
    print("   results = predict_multiple_images(['img1.jpg', 'img2.jpg'])")
    print("   # Process multiple images at once")
    
    print("\n4. YOUR MODEL CAN DETECT:")
    print("   • Bird-drop - Solar panels with bird droppings")
    print("   • Clean - Clean, well-maintained panels")
    print("   • Dusty - Dusty or dirty panels")
    print("   • Electrical-damage - Electrically damaged panels")
    print("   • Physical-Damage - Physically damaged panels")
    print("   • Snow-Covered - Snow-covered panels")
    
    print("\n" + "="*60)
    print("READY TO USE! 🚀")
    print("="*60)

def quick_test():
    """Quick test with a sample image from the dataset"""
    if not check_training_status():
        return
    
    print("\n🧪 QUICK TEST:")
    print("Testing with a sample image from your dataset...")
    
    # Find a sample image
    sample_paths = []
    for class_name in ['Clean', 'Dusty', 'Bird-drop']:
        class_path = f'archive/Faulty_solar_panel/{class_name}'
        if os.path.exists(class_path):
            for file in os.listdir(class_path):
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    sample_paths.append(os.path.join(class_path, file))
                    break
    
    if sample_paths:
        print(f"Found sample images: {len(sample_paths)}")
        print("You can test with:")
        for path in sample_paths[:3]:  # Show first 3
            print(f"  • {path}")
    else:
        print("No sample images found in dataset")

if __name__ == "__main__":
    demo_prediction_features()
    quick_test()
    
    print("\n📖 For complete usage instructions, see README.md")
    print("📖 For quick setup guide, see QUICK_START.md")
