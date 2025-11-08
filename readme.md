Water Pollution Detection System
An AI-powered web application to detect water pollution from images using a Convolutional Neural Network (CNN). Users can upload a water image or provide an image URL, and the app predicts whether the water is Clean or Polluted.

🌍 Problem Statement

Water pollution is a major environmental issue affecting human health and ecosystems. Manual monitoring is time-consuming and expensive.
This project automates water quality detection using image analysis and deep learning.

🧠 Model Architecture & Performance

Type: CNN using TensorFlow/Keras
Input Size: 224x224 RGB images
Output Classes: Clean / Polluted
Training Metrics: (Add your training/validation accuracy and loss here)

🖥 Web Application

Built with: Streamlit

Features:

Upload a local image or provide an image URL
Automatic prediction with confidence score
Clean water shows balloons; Polluted water shows a warning
Image and prediction displayed side by side

Run Locally:
git clone https://github.com/Rajasree-25/water_pollution_detection.git

cd water_pollution_detection/app
pip install -r ../requirements.txt
streamlit run app.py

🌐 Live Deployment

Access the live demo here:
https://share.streamlit.io/Rajasree-25/water_pollution_detection/main/app/app.py

🔮 Future Improvements
Add more water quality categories
Real-time video monitoring
Mobile app integration

👨‍💻 Developer

Developed by: Rajasree
Built using TensorFlow & Streamlit
