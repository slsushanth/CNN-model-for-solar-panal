"""
Run fast solar panel training - much quicker than the original!
"""

import subprocess
import sys
import os

def run_fast_training():
    """Run the fast training script"""
    print("🚀 Starting FAST Solar Panel Training...")
    print("=" * 50)
    print("This version will train in 5-10 minutes instead of 1-2 hours!")
    print("=" * 50)
    
    # Check if virtual environment exists
    venv_path = ".venv/Scripts/python.exe"
    if os.path.exists(venv_path):
        print("✅ Using virtual environment")
        python_cmd = venv_path
    else:
        print("⚠️ Using system Python")
        python_cmd = "python"
    
    try:
        # Run the fast training script
        result = subprocess.run([python_cmd, "solarmode_fast.py"], 
                              capture_output=False, text=True)
        
        if result.returncode == 0:
            print("\n🎉 FAST TRAINING COMPLETED!")
            print("Model saved as: solar_panel_detector_fast.h5")
        else:
            print(f"\n❌ Training failed with return code: {result.returncode}")
            
    except Exception as e:
        print(f"\n❌ Error running training: {e}")

if __name__ == "__main__":
    run_fast_training()
