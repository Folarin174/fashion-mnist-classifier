import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf

# Load model
model = tf.keras.models.load_model('fashion_model.keras')

class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

st.title('👗 Fashion MNIST Classifier')
st.write('Upload a grayscale clothing image to classify it!')

uploaded_file = st.file_uploader('Choose an image...', type=['png', 'jpg', 'jpeg'])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('L')
    image = image.resize((28, 28))
    
    st.image(uploaded_file, caption='Uploaded Image', width=150)
    
    img_array = np.array(image) / 255.0
    img_array = img_array.reshape(1, 28, 28, 1)
    
    predictions = model.predict(img_array)
    predicted_class = class_names[np.argmax(predictions)]
    confidence = round(float(np.max(predictions)) * 100, 2)
    
    st.success(f'Prediction: **{predicted_class}**')
    st.metric('Confidence', f'{confidence}%')
    
    st.subheader('All Class Probabilities')
    for i, (name, prob) in enumerate(zip(class_names, predictions[0])):
        st.progress(float(prob), text=f'{name}: {round(float(prob) * 100, 2)}%')