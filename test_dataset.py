"""
Test if the dataset is properly structured and accessible
"""

import os
import glob

print("Testing Solar Panel Dataset...")
print("=" * 50)

dataset_path = "archive/Faulty_solar_panel"

if not os.path.exists(dataset_path):
    print(f"❌ Dataset not found at: {dataset_path}")
    exit(1)

print(f"✅ Dataset found at: {dataset_path}")

# Check each class
classes = ['Bird-drop', 'Clean', 'Dusty', 'Electrical-damage', 'Physical-Damage', 'Snow-Covered']
total_images = 0

print("\nClass Statistics:")
print("-" * 30)

for class_name in classes:
    class_path = os.path.join(dataset_path, class_name)
    if os.path.exists(class_path):
        # Count image files
        image_files = glob.glob(os.path.join(class_path, "*.jpg")) + \
                     glob.glob(os.path.join(class_path, "*.JPG")) + \
                     glob.glob(os.path.join(class_path, "*.jpeg")) + \
                     glob.glob(os.path.join(class_path, "*.png"))
        
        count = len(image_files)
        total_images += count
        print(f"✅ {class_name:20} {count:3d} images")
    else:
        print(f"❌ {class_name:20} NOT FOUND")

print("-" * 30)
print(f"Total images: {total_images}")

if total_images > 0:
    print("\n🎉 Dataset is ready for training!")
    print("\nYour model will be able to detect:")
    print("• Bird-drop - Solar panels with bird droppings")
    print("• Clean - Clean, well-maintained panels")
    print("• Dusty - Dusty or dirty panels")
    print("• Electrical-damage - Electrically damaged panels")
    print("• Physical-Damage - Physically damaged panels")
    print("• Snow-Covered - Snow-covered panels")
    
    print(f"\nNext steps:")
    print("1. Fix TensorFlow installation (see FIX_TENSORFLOW.md)")
    print("2. Run: python solarmode.py")
    print("3. Train your model!")
else:
    print("\n❌ No images found in dataset")
