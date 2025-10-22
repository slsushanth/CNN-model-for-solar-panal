"""
Test which packages are installed and working
"""

print("Testing installed packages...")
print("=" * 60)

packages_status = []

# Test pandas
try:
    import pandas as pd
    packages_status.append(("✅ pandas", pd.__version__))
except ImportError as e:
    packages_status.append(("❌ pandas", str(e)))

# Test numpy
try:
    import numpy as np
    packages_status.append(("✅ numpy", np.__version__))
except ImportError as e:
    packages_status.append(("❌ numpy", str(e)))

# Test matplotlib
try:
    import matplotlib
    packages_status.append(("✅ matplotlib", matplotlib.__version__))
except ImportError as e:
    packages_status.append(("❌ matplotlib", str(e)))

# Test seaborn
try:
    import seaborn as sns
    packages_status.append(("✅ seaborn", sns.__version__))
except ImportError as e:
    packages_status.append(("❌ seaborn", str(e)))

# Test opencv
try:
    import cv2
    packages_status.append(("✅ opencv-python", cv2.__version__))
except ImportError as e:
    packages_status.append(("❌ opencv-python", str(e)))

# Test visualkeras (needs TensorFlow)
try:
    import visualkeras
    packages_status.append(("✅ visualkeras", "installed"))
except Exception as e:
    packages_status.append(("❌ visualkeras", "needs TensorFlow"))

# Test tensorflow
try:
    import tensorflow as tf
    packages_status.append(("✅ tensorflow", tf.__version__))
except ImportError as e:
    packages_status.append(("❌ tensorflow", "NOT INSTALLED"))

print("\nPackage Status:")
print("-" * 60)
for name, version in packages_status:
    print(f"{name:25} {version}")

print("=" * 60)

# Count working vs broken
working = sum(1 for name, _ in packages_status if name.startswith("✅"))
total = len(packages_status)

print(f"\nSummary: {working}/{total} packages working")

if "❌ tensorflow" in [name for name, _ in packages_status]:
    print("\n⚠️  TensorFlow is not installed!")
    print("📖 See FIX_TENSORFLOW.md for solutions")
    print("\nQuick fix:")
    print("1. Enable Windows Long Paths (see FIX_TENSORFLOW.md)")
    print("2. Restart computer")
    print("3. Run: pip install tensorflow==2.15.0")
else:
    print("\n🎉 All packages installed! Ready to use!")
    print("Run: python solarmode.py")

print("=" * 60)

