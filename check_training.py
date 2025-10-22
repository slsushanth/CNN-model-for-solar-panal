"""
Check training progress and show status
"""

import os
import time
from datetime import datetime

def check_training_progress():
    """Check if training is complete and show status"""
    print("🔍 Checking Solar Panel Detection Training Status...")
    print("=" * 60)
    
    # Check if model file exists
    model_file = 'solar_panel_detector.h5'
    if os.path.exists(model_file):
        # Get file modification time
        mod_time = os.path.getmtime(model_file)
        mod_datetime = datetime.fromtimestamp(mod_time)
        
        print("✅ TRAINING COMPLETE!")
        print(f"📁 Model saved: {model_file}")
        print(f"⏰ Completed at: {mod_datetime.strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Get file size
        file_size = os.path.getsize(model_file) / (1024 * 1024)  # MB
        print(f"📊 Model size: {file_size:.1f} MB")
        
        print("\n🎉 Your solar panel detection model is ready!")
        print("\nYou can now:")
        print("• Upload any solar panel image for instant prediction")
        print("• Detect 6 different conditions (Clean, Dirty, Bird-drop, etc.)")
        print("• Get confidence percentages")
        print("• Process multiple images at once")
        
        return True
    else:
        print("⏳ Training in progress...")
        print("📊 Model file not yet created")
        print("\nTraining includes:")
        print("• Initial training: 15 epochs")
        print("• Fine-tuning: 15 epochs")
        print("• Estimated time: 30-60 minutes")
        
        print("\n🔄 Check back in a few minutes!")
        return False

def show_usage_examples():
    """Show how to use the trained model"""
    print("\n" + "=" * 60)
    print("HOW TO USE YOUR TRAINED MODEL")
    print("=" * 60)
    
    print("\n1. PREDICT SINGLE IMAGE:")
    print("   python -c \"")
    print("   import tensorflow as tf")
    print("   model = tf.keras.models.load_model('solar_panel_detector.h5')")
    print("   # Use predict_solar_panel_status('image.jpg')")
    print("   \"")
    
    print("\n2. INTERACTIVE UPLOAD:")
    print("   # Add this to your script:")
    print("   upload_and_predict()")
    
    print("\n3. BATCH PREDICTION:")
    print("   results = predict_multiple_images(['img1.jpg', 'img2.jpg'])")
    
    print("\n4. YOUR MODEL DETECTS:")
    print("   • Bird-drop - Panels with bird droppings")
    print("   • Clean - Clean, well-maintained panels")
    print("   • Dusty - Dusty or dirty panels")
    print("   • Electrical-damage - Electrically damaged")
    print("   • Physical-Damage - Physically damaged")
    print("   • Snow-Covered - Snow-covered panels")

if __name__ == "__main__":
    is_complete = check_training_progress()
    
    if is_complete:
        show_usage_examples()
    
    print("\n" + "=" * 60)
    print("Run this script anytime to check training status!")
    print("=" * 60)
