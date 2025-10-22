"""
Quick status check for solar panel detection project
"""

import os
import time

def quick_status():
    """Quick status check"""
    print("🔍 Solar Panel Detection - Quick Status Check")
    print("=" * 50)
    
    # Check for model files
    fast_model = 'solar_panel_detector_fast.h5'
    original_model = 'solar_panel_detector.h5'
    
    if os.path.exists(fast_model):
        mod_time = os.path.getmtime(fast_model)
        size = os.path.getsize(fast_model) / (1024 * 1024)
        print(f"✅ FAST MODEL READY!")
        print(f"📁 File: {fast_model}")
        print(f"📊 Size: {size:.1f} MB")
        print(f"⏰ Created: {time.ctime(mod_time)}")
        return True
    elif os.path.exists(original_model):
        mod_time = os.path.getmtime(original_model)
        size = os.path.getsize(original_model) / (1024 * 1024)
        print(f"✅ ORIGINAL MODEL READY!")
        print(f"📁 File: {original_model}")
        print(f"📊 Size: {size:.1f} MB")
        print(f"⏰ Created: {time.ctime(mod_time)}")
        return True
    else:
        print("⏳ Training in progress...")
        print("📊 No model file found yet")
        return False

def show_next_steps():
    """Show what to do next"""
    print("\n🎯 NEXT STEPS:")
    print("1. Wait for training to complete")
    print("2. Run: python predict_image.py")
    print("3. Upload any solar panel image")
    print("4. Get instant AI predictions!")
    
    print("\n🚀 PREDICTION FEATURES:")
    print("• Upload any solar panel photo")
    print("• Detect 6 conditions (Clean, Dirty, Bird-drop, etc.)")
    print("• Get confidence percentages")
    print("• Color-coded results (Green = Clean, Red = Needs Attention)")

if __name__ == "__main__":
    is_ready = quick_status()
    
    if is_ready:
        print("\n🎉 READY TO USE!")
        print("Run: python predict_image.py")
    else:
        show_next_steps()
    
    print("\n" + "=" * 50)
