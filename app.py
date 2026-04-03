import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Fruit Freshness AI", page_icon="🍎", layout="centered")

# --- LOAD MODEL (Cached so it only loads once) ---
@st.cache_resource
def load_my_model():
    return tf.keras.models.load_model('freshness_detection_model.keras')

model = load_my_model()

# --- DICTIONARIES & DATABASES ---
idx_to_class = {
    0: 'freshapples', 1: 'freshbanana', 2: 'freshoranges', 3: 'freshtomato',
    4: 'rottenapples', 5: 'rottenbanana', 6: 'rottenoranges', 7: 'rottentomato'
}

emojis = {'Apples': '🍎', 'Banana': '🍌', 'Oranges': '🍊', 'Tomato': '🍅'}

# 🧠 NEW: Smart Kitchen Database
FRUIT_KNOWLEDGE = {
    "Apples": {
        "vitamins": "Vitamin C, Vitamin K, Vitamin B6",
        "minerals": "Potassium, Manganese, Copper",
        "fresh_storage": "Keep in the crisper drawer of your fridge for up to 3-4 weeks. Keep away from other produce, as apples release ethylene gas which ripens other fruits quickly.",
        "rotten_storage": "Discard or compost immediately. 'One bad apple spoils the bunch' is true—the mold and extra ethylene will rapidly rot nearby fruit!",
        "fun_fact": "Apples float in water because they are actually 25% air!"
    },
    "Banana": {
        "vitamins": "Vitamin B6, Vitamin C",
        "minerals": "Potassium, Magnesium",
        "fresh_storage": "Store at room temperature. Once perfectly ripe, you can put them in the fridge. The peel will turn black, but the fruit inside will stay perfectly fresh for days.",
        "rotten_storage": "If overripe (brown/mushy), peel and freeze them for smoothies or bake banana bread! If actively molding or leaking, compost them.",
        "fun_fact": "Botanically speaking, bananas are classified as berries, while strawberries are not!"
    },
    "Oranges": {
        "vitamins": "High in Vitamin C, Folate, Thiamine",
        "minerals": "Calcium, Potassium",
        "fresh_storage": "Store loose in the crisper drawer of your fridge for up to 2 months, or on the counter for about a week. Do not store in sealed plastic bags as they need airflow.",
        "rotten_storage": "Citrus mold spreads quickly through spores. Throw it in the compost bin immediately and wipe down the area where it was sitting.",
        "fun_fact": "Navel oranges are named that because the blossom end resembles a human belly button."
    },
    "Tomato": {
        "vitamins": "Vitamin C, Vitamin K1, Folate",
        "minerals": "Potassium, powerful antioxidants like Lycopene",
        "fresh_storage": "Always store at room temperature, stem-side down! Refrigerating fresh tomatoes destroys their cellular structure, making them mealy and removing their flavor.",
        "rotten_storage": "Rotten tomatoes attract fruit flies very quickly. Discard or compost immediately.",
        "fun_fact": "Tomatoes are technically a fruit, but legally classified as a vegetable in the US since an 1893 Supreme Court ruling!"
    }
}

# --- UI HEADER ---
st.title("🍎 Smart Kitchen: AI Freshness Detector")
st.markdown("""
Welcome! Upload an image or take a picture with your webcam. Our AI will detect the freshness of your fruit and provide smart nutritional and storage advice.
""")
st.divider()

# --- INPUT SELECTION ---
option = st.radio("Choose Input Method:", ("Upload Image", "Use Webcam"), horizontal=True)

image_data = None

if option == "Upload Image":
    image_data = st.file_uploader("Choose a fruit image...", type=["jpg", "jpeg", "png"])
else:
    image_data = st.camera_input("Take a picture of the fruit")

# --- PREDICTION LOGIC ---
if image_data is not None:
    # 1. Display the image
    col1, col2 = st.columns([1, 1])
    
    with col1:
        img = Image.open(image_data)
        st.image(img, caption="Analyzed Image", use_container_width=True)
        
    # 2. Preprocess the image
    img_rgb = img.convert('RGB').resize((224, 224))
    img_array = np.array(img_rgb, dtype=np.float32)
    img_batch = np.expand_dims(img_array, axis=0)
    
    # 3. Make Prediction
    with col2:
        st.subheader("AI Analysis Results")
        with st.spinner("Analyzing AI patterns..."):
            predictions = model.predict(img_batch, verbose=0)[0]
            top_index = np.argmax(predictions)
            confidence = predictions[top_index] * 100
            predicted_class = idx_to_class[top_index]
            
            # 🔥 THE NEW UNKNOWN OBJECT SHIELD 🔥
            # If confidence is too low, reject the image gently
            if confidence < 70.0:  
                st.warning("⚠️ **Object Not Recognized**")
                st.write(f"I am only **{confidence:.1f}%** sure about this image. It doesn't look like a clear picture of an Apple, Banana, Orange, or Tomato. Please try another image!")
                st.stop() # This stops the rest of the code from running!
            
            # If it passes the threshold, format text normally
            product_name = predicted_class.replace('fresh', '').replace('rotten', '').capitalize()
            emoji = emojis.get(product_name, '🔍')
            is_fresh = predicted_class.startswith('fresh')
            
            # Display Results
            st.markdown(f"### {emoji} {product_name}")
            
            if is_fresh:
                st.success(f"**Status:** FRESH & GOOD TO EAT! ✅")
            else:
                st.error(f"**Status:** ROTTEN / SPOILED ❌")
                
            st.metric(label="AI Confidence", value=f"{confidence:.2f}%")
            st.progress(int(confidence) / 100)

    # 4. 🔥 NEW: Dynamic Info Panels 🔥
    st.divider()
    st.subheader("📚 Fruit Knowledge Base")
    
    # Grab the data for the detected fruit
    info = FRUIT_KNOWLEDGE.get(product_name, {})
    
    if info:
        # We use st.tabs to make a highly interactive, click-friendly layout
        tab1, tab2, tab3 = st.tabs(["🩺 Nutrition", "📦 Storage Guide", "💡 Fun Fact"])
        
        with tab1:
            st.markdown(f"**Vitamins:** {info['vitamins']}")
            st.markdown(f"**Minerals:** {info['minerals']}")
            
        with tab2:
            if is_fresh:
                st.info(f"**How to Store:** {info['fresh_storage']}")
            else:
                st.warning(f"**Action Required:** {info['rotten_storage']}")
                
        with tab3:
            st.markdown(f"*{info['fun_fact']}*")