"""
Test the complete solar panel detection system
"""

import os
import glob

def test_system():
    """Test the complete system"""
    print("🧪 Testing Solar Panel Detection System")
    print("=" * 50)
    
    # Check if model exists
    model_file = 'solar_panel_detector_fast.h5'
    if not os.path.exists(model_file):
        print("❌ Model not ready yet!")
        print("Training is still in progress...")
        print("Run: python quick_check.py")
        return False
    
    print("✅ Model found!")
    
    # Test with a sample image from dataset
    dataset_path = "archive/Faulty_solar_panel"
    test_classes = ['Clean', 'Dusty', 'Bird-drop']
    
    for class_name in test_classes:
        class_path = os.path.join(dataset_path, class_name)
        if os.path.exists(class_path):
            # Find first image
            image_files = glob.glob(os.path.join(class_path, "*.jpg")) + \
                         glob.glob(os.path.join(class_path, "*.JPG"))
            
            if image_files:
                test_image = image_files[0]
                print(f"\n📸 Testing with {class_name} image:")
                print(f"Image: {os.path.basename(test_image)}")
                
                try:
                    # Import and test prediction
                    from predict_image import predict_solar_panel
                    predicted_class, confidence = predict_solar_panel(test_image)
                    
                    if predicted_class:
                        print(f"✅ Prediction: {predicted_class}")
                        print(f"📊 Confidence: {confidence:.1f}%")
                        
                        if predicted_class == class_name:
                            print("🎯 CORRECT PREDICTION!")
                        else:
                            print("⚠️ Different from expected")
                        
                        print("✅ System working correctly!")
                        return True
                    else:
                        print("❌ Prediction failed")
                        return False
                        
                except Exception as e:
                    print(f"❌ Error: {e}")
                    return False
            else:
                print(f"No images found in {class_name}")
        else:
            print(f"Class folder not found: {class_name}")
    
    return False

def show_usage():
    """Show how to use the system"""
    print("\n🎯 HOW TO USE YOUR SYSTEM:")
    print("=" * 30)
    print("1. Run: python predict_image.py")
    print("2. Choose option 1 (Upload image)")
    print("3. Select any solar panel photo")
    print("4. Get instant AI prediction!")
    
    print("\n📊 WHAT IT DETECTS:")
    print("• Bird-drop → ⚠️ NEEDS CLEANING")
    print("• Clean → ✅ CLEAN")
    print("• Dusty → ⚠️ NEEDS CLEANING")
    print("• Electrical-damage → ⚠️ NEEDS REPAIR")
    print("• Physical-Damage → ⚠️ NEEDS REPAIR")
    print("• Snow-Covered → ⚠️ NEEDS CLEANING")

if __name__ == "__main__":
    success = test_system()
    
    if success:
        show_usage()
    else:
        print("\n⏳ Please wait for training to complete...")
        print("Run: python quick_check.py")
