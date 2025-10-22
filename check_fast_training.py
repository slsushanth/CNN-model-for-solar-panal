"""
Check fast training progress
"""

import os
import time
from datetime import datetime

def check_fast_training():
    """Check if fast training is complete"""
    print("🔍 Checking FAST Solar Panel Training Status...")
    print("=" * 50)
    
    # Check if fast model file exists
    model_file = 'solar_panel_detector_fast.h5'
    if os.path.exists(model_file):
        # Get file modification time
        mod_time = os.path.getmtime(model_file)
        mod_datetime = datetime.fromtimestamp(mod_time)
        
        print("🎉 FAST TRAINING COMPLETE!")
        print(f"📁 Model saved: {model_file}")
        print(f"⏰ Completed at: {mod_datetime.strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Get file size
        file_size = os.path.getsize(model_file) / (1024 * 1024)  # MB
        print(f"📊 Model size: {file_size:.1f} MB")
        
        print("\n🚀 Your FAST solar panel detection model is ready!")
        print("\nYou can now:")
        print("• Upload any solar panel image for instant prediction")
        print("• Detect 6 different conditions (Clean, Dirty, Bird-drop, etc.)")
        print("• Get confidence percentages")
        print("• Much faster than the original model!")
        
        return True
    else:
        print("⏳ Fast training in progress...")
        print("📊 Model file not yet created")
        print("\nFast training includes:")
        print("• Only 5 epochs (instead of 30)")
        print("• MobileNetV2 (faster than VGG16)")
        print("• Smaller image size (224x224)")
        print("• Estimated time: 5-10 minutes")
        
        print("\n🔄 Check back in a few minutes!")
        return False

def show_fast_usage():
    """Show how to use the fast trained model"""
    print("\n" + "=" * 50)
    print("HOW TO USE YOUR FAST MODEL")
    print("=" * 50)
    
    print("\n1. PREDICT SINGLE IMAGE:")
    print("   python -c \"")
    print("   import tensorflow as tf")
    print("   model = tf.keras.models.load_model('solar_panel_detector_fast.h5')")
    print("   # Use predict_solar_panel_status('image.jpg')")
    print("   \"")
    
    print("\n2. INTERACTIVE UPLOAD:")
    print("   upload_and_predict()")
    
    print("\n3. FAST MODEL BENEFITS:")
    print("   • Trains in 5-10 minutes (vs 1-2 hours)")
    print("   • Still detects all 6 conditions")
    print("   • Good accuracy for quick results")
    print("   • Smaller file size")

if __name__ == "__main__":
    is_complete = check_fast_training()
    
    if is_complete:
        show_fast_usage()
    
    print("\n" + "=" * 50)
    print("Run this script anytime to check fast training status!")
    print("=" * 50)
