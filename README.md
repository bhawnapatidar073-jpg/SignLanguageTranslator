# Sign Language Translator 🤟

### Vision-Based Gesture Recognition System for Sign Language Translation

## 📌 Project Overview

The Sign Language Translator is a computer vision and machine learning-based project that recognizes hand gestures using a webcam.

It uses MediaPipe to detect 21 hand landmarks and a Random Forest machine learning classifier to recognize trained hand gestures in real time.

The main objective is to make communication easier by converting recognized hand gestures into readable text.

## 🎯 Key Features

- Real-time hand detection using a webcam.
- Detection of 21 hand landmarks using MediaPipe.
- Hand feature extraction for gesture recognition.
- Machine learning-based gesture classification.
- Random Forest model for prediction.
- Live gesture recognition using OpenCV.

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Computer Vision:** OpenCV
- **Hand Tracking:** MediaPipe
- **Data Processing:** NumPy, Pandas
- **Machine Learning:** Scikit-learn (Random Forest)
- **Model Storage:** Joblib

## 📂 Project Structure

```text
SignLanguageTranslator/
│
├── Dataset/
│
├── models/
│   └── gesture_model.pkl
│
├── src/
│   ├── hand_landmarks.py
│   ├── feature_extraction.py
│   ├── check_features.py
│   ├── train_model.py
│   └── live_prediction.py
│
├── dataset_check.py
├── hand_landmarks.py
├── webcam_test.py
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/SignLanguageTranslator.git
```

### 2. Open the project folder

```bash
cd SignLanguageTranslator
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment (Windows)

```bash
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install opencv-python mediapipe numpy pandas scikit-learn joblib
```

## 🚀 How to Run

### Step 1: Train the model

```bash
python src/train_model.py
```

### Step 2: Start live gesture recognition

```bash
python src/live_prediction.py
```

### Step 3: Test hand gestures

- Allow webcam access.
- Show your hand in front of the camera.
- Perform a gesture included in the training dataset.
- View the predicted gesture on the screen.

## 🧠 How It Works

1. **Webcam Input:** Captures live video using OpenCV.
2. **Hand Detection:** MediaPipe detects the hand and identifies 21 landmarks.
3. **Feature Extraction:** Extracts landmark coordinates as numerical features.
4. **Model Training:** Random Forest learns patterns from the gesture dataset.
5. **Gesture Prediction:** The trained model predicts the gesture in real time.
6. **Text Output:** Displays the recognized gesture.

## 🔮 Future Improvements

- Support for more sign language gestures.
- Recognition of dynamic hand movements.
- Sentence formation from recognized gestures.
- Text-to-speech conversion.
- Improved accuracy under different lighting conditions.

## 👩‍💻 Developed By

**Bhawna Patidar**

B.Tech – Computer Science and Engineering

GitHub: https://github.com/bhawnap patidar073-jpg

---

*This project is developed as part of an academic project focused on Artificial Intelligence, Machine Learning and Human-Computer Interaction.*