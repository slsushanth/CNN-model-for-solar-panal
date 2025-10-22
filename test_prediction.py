"""
Test prediction with a sample image from your dataset
"""

import os
import glob
import tensorflow as tf

def test_with_sample_image():
    """Test prediction with a sample image from the dataset"""
    
    print("🧪 Testing Solar Panel Prediction...")
    print("=" * 40)
    
    # Check if model exists
    if not os.path.exists('solar_panel_detector_fast.h5'):
        print("❌ Model not ready yet!")
        print("Training is still in progress...")
        print("Run: python check_fast_training.py")
        return
    
    # Find a sample image from each class
    dataset_path = "archive/Faulty_solar_panel"
    classes = ['Clean', 'Dusty', 'Bird-drop']
    
    for class_name in classes:
        class_path = os.path.join(dataset_path, class_name)
        if os.path.exists(class_path):
            # Find first image file
            image_files = glob.glob(os.path.join(class_path, "*.jpg")) + \
                         glob.glob(os.path.join(class_path, "*.JPG"))
            
            if image_files:
                sample_image = image_files[0]
                print(f"\n📸 Testing with {class_name} image:")
                print(f"Image: {sample_image}")
                
                # Import and run prediction
                try:
                    from predict_image import predict_solar_panel
                    predicted_class, confidence = predict_solar_panel(sample_image)
                    
                    if predicted_class:
                        print(f"✅ Prediction: {predicted_class} ({confidence:.1f}%)")
                        if predicted_class == class_name:
                            print("🎯 Correct prediction!")
                        else:
                            print("⚠️ Different from expected class")
                    break
                except Exception as e:
                    print(f"❌ Error: {e}")
                    break
            else:
                print(f"No images found in {class_name}")
        else:
            print(f"Class folder not found: {class_name}")

if __name__ == "__main__":
    test_with_sample_image()
