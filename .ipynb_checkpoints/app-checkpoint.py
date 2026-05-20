import streamlit as st
import numpy as np
from PIL import Image
import torch
import torch.nn as nn

class FashionCNN(nn.Module):
    def __init__(self):
        super(FashionCNN, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3), nn.ReLU()
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 3 * 3, 128), nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 10)
        )
    def forward(self, x):
        return self.fc(self.conv(x))

class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

model = FashionCNN()
model.load_state_dict(torch.load('fashion_model_pytorch.pth', map_location='cpu'))
model.eval()

st.title('👗 Fashion MNIST Classifier')
st.write('Upload a grayscale clothing image to classify it!')

uploaded_file = st.file_uploader('Choose an image...', type=['png', 'jpg', 'jpeg'])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('L')
    image = image.resize((28, 28))
    st.image(uploaded_file, caption='Uploaded Image', width=150)

    img_array = np.array(image) / 255.0
    img_tensor = torch.FloatTensor(img_array).unsqueeze(0).unsqueeze(0)

    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]
        predicted_class = class_names[torch.argmax(probabilities).item()]
        confidence = round(float(torch.max(probabilities).item()) * 100, 2)

    st.success(f'Prediction: **{predicted_class}**')
    st.metric('Confidence', f'{confidence}%')

    st.subheader('All Class Probabilities')
    for name, prob in zip(class_names, probabilities):
        st.progress(float(prob), text=f'{name}: {round(float(prob) * 100, 2)}%')