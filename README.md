# 🔍 Solar Panel Detection System

An AI-powered system that detects and classifies solar panel conditions using deep learning. Upload any solar panel image and get instant predictions about whether it's clean or needs maintenance.

## 🎯 Features

- **Image Upload & Prediction**: Upload any solar panel image for instant analysis
- **6 Condition Detection**: Detects Clean, Dirty, Bird-drop, Electrical-damage, Physical-Damage, and Snow-Covered panels
- **Confidence Scores**: Shows prediction confidence percentages
- **Visual Results**: Color-coded results (Green = Clean, Red = Needs Attention)
- **Fast Training**: Optimized for quick model training (5-10 minutes)

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- TensorFlow 2.x
- Required packages (see requirements.txt)

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/slsushanth/CNN-model-for-solar-panal.git
   cd CNN-model-for-solar-panal
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Train the model:**
   ```bash
   python solarmode_fast.py
   ```

4. **Run predictions:**
   ```bash
   python predict_image.py
   ```

## 📊 Dataset

The system is trained on a dataset containing 1,730 solar panel images across 6 classes:

- **Clean**: 384 images (clean, well-maintained panels)
- **Dusty**: 380 images (dusty/dirty panels)
- **Bird-drop**: 380 images (panels with bird droppings)
- **Electrical-damage**: 202 images (electrically damaged panels)
- **Physical-Damage**: 138 images (physically damaged panels)
- **Snow-Covered**: 246 images (snow-covered panels)

## 🎯 How to Use

### Method 1: Interactive Upload
```bash
python predict_image.py
# Choose option 1: Upload image interactively
# Select your solar panel photo
# Get instant results!
```

### Method 2: Direct Path
```bash
python predict_image.py
# Choose option 2: Provide image path
# Enter: C:\path\to\your\solar_panel.jpg
# Get instant results!
```

## 📈 Model Architecture

- **Base Model**: MobileNetV2 (pre-trained on ImageNet)
- **Input Size**: 224x224 pixels
- **Output**: 6 classes
- **Training**: 5 epochs (fast training)
- **Transfer Learning**: Frozen base layers with custom classifier

## 🎨 Results

The system provides:
- **Predicted Condition**: One of 6 possible states
- **Confidence Percentage**: How sure the AI is (0-100%)
- **Visual Display**: Your image with prediction overlay
- **Color Coding**: Green for clean, Red for issues

### Sample Output:
```
🎯 PREDICTION RESULTS:
Condition: Clean
Confidence: 91.0%
Status: ✅ CLEAN
```

## 📁 Project Structure

```
CNN-model-for-solar-panal/
├── solarmode_fast.py          # Fast training script
├── predict_image.py           # Main prediction script
├── test_system.py            # System testing
├── requirements.txt          # Dependencies
├── README.md                # This file
└── archive/
    └── Faulty_solar_panel/   # Training dataset
        ├── Clean/
        ├── Dusty/
        ├── Bird-drop/
        ├── Electrical-damage/
        ├── Physical-Damage/
        └── Snow-Covered/
```

## 🧪 Testing

Test the system with sample images:
```bash
python test_system.py
```

Check training status:
```bash
python quick_check.py
```

## 📋 Requirements

- pandas>=2.3.0
- numpy>=1.23.5,<2.0
- seaborn>=0.12.0
- matplotlib>=3.7.0
- tensorflow==2.15.0
- opencv-python>=4.8.0
- visualkeras>=0.2.0

## 🎯 Detection Classes

| Condition | Status | Action Required |
|-----------|--------|-----------------|
| **Clean** | ✅ CLEAN | No action needed |
| **Dusty** | ⚠️ NEEDS CLEANING | Clean the panels |
| **Bird-drop** | ⚠️ NEEDS CLEANING | Remove bird droppings |
| **Electrical-damage** | ⚠️ NEEDS REPAIR | Contact technician |
| **Physical-Damage** | ⚠️ NEEDS REPAIR | Contact technician |
| **Snow-Covered** | ⚠️ NEEDS CLEANING | Remove snow |

## 🚀 Performance

- **Training Time**: 5-10 minutes (fast version)
- **Prediction Time**: < 1 second per image
- **Accuracy**: High accuracy on validation set
- **Model Size**: ~9MB (MobileNetV2)

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📄 License

This project is open source and available under the MIT License.

## 👨‍💻 Author

**slsushanth**
- GitHub: [@slsushanth](https://github.com/slsushanth)

## 🙏 Acknowledgments

- Dataset: Solar panel fault detection dataset
- Framework: TensorFlow/Keras
- Base Model: MobileNetV2 (Google)

---

**Ready to detect solar panel conditions with AI!** 🚀