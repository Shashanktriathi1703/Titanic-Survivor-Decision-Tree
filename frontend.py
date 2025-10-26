import streamlit as st
import pickle
import joblib # Import joblib for robust file loading
import numpy as np
import pandas as pd

# --- CONFIGURATION ---
st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

# --- GLOBAL VARIABLES & MODEL LOADING ---

@st.cache_resource
def load_assets():
    """Loads the model, scaler, and columns files using joblib for robust version compatibility."""
    try:
        # Using joblib.load() is often more reliable for Scikit-learn objects 
        # like models and scalers, as it handles versioning better than raw pickle.
        model = joblib.load('decision_tree_titanic.pkl')
        scaler = joblib.load('scaler.pkl')
        
        # We'll use pickle.load for the columns file since it's just a simple list/array
        with open('columns.pkl', 'rb') as f:
            model_columns = pickle.load(f)
            
        return model, scaler, model_columns
    except FileNotFoundError:
        st.error("Error: Model or preprocessing files (scaler.pkl, columns.pkl, decision_tree_titanic.pkl) not found. Please ensure they are in the same directory.")
        return None, None, None
    except Exception as e:
        # Display the specific error for better debugging
        st.error(f"Error loading assets: Could not load pickled objects. This is often due to a Python/Scikit-learn version mismatch. Details: {e}")
        return None, None, None

model, scaler, model_columns = load_assets()

# --- HELPER FUNCTION FOR FEATURE ENGINEERING (Adopted from previous app.py) ---

def get_model_input_vector(data, model_columns):
    """
    Transforms raw user data into the fixed-size vector expected by the model.
    This simulates the preprocessing that happened during training.
    """
    
    pclass = data['pclass']
    sex = data['sex']
    sibsp = data['sibsp']
    parch = data['parch']
    fare = data['fare']
    embarked_town = data['embark_town']
    
    # 1. Initialize input dictionary based on model_columns
    input_data = {col: 0.0 for col in model_columns}
    
    # 2. Assign raw numerical/ordinal features
    input_data['pclass'] = float(pclass)
    input_data['sibsp'] = float(sibsp)
    input_data['parch'] = float(parch)
    input_data['fare'] = float(fare)

    # 3. Handle Categorical/Boolean Features (Based on model training assumptions)
    
    # Sex and adult_male
    if sex == 'male':
        input_data['sex'] = 1.0 
        input_data['adult_male'] = 1.0 
    else: # female
        input_data['sex'] = 0.0
        input_data['adult_male'] = 0.0
    
    # Embarked/Embark_town (Ordinal Encoding assumed: C=0, Q=1, S=2)
    if embarked_town == 'Southampton':
        input_data['embarked'] = 2.0 
        input_data['embark_town'] = 2.0 
    elif embarked_town == 'Queenstown':
        input_data['embarked'] = 1.0 
        input_data['embark_town'] = 1.0 
    else: # Cherbourg
        input_data['embarked'] = 0.0 
        input_data['embark_town'] = 0.0

    # Class (Ordinal Encoding assumed: 1st=0, 2nd=1, 3rd=2)
    if pclass == 1:
        input_data['class'] = 0.0 
    elif pclass == 2:
        input_data['class'] = 1.0 
    else: # pclass == 3
        input_data['class'] = 2.0 

    # Alone (Derived feature)
    input_data['alone'] = 1.0 if sibsp == 0 and parch == 0 else 0.0
        
    # Who (Simplified: man=0, woman=1, child=2)
    if input_data['adult_male'] == 1.0:
        input_data['who'] = 0.0 # Man
    elif sex == 'female':
        # Simple assumption: woman if female and not a child (we lack age data)
        input_data['who'] = 1.0 # Woman 
    else:
        input_data['who'] = 2.0 # Fallback/Edge case (Child)
        
    # Create the initial feature vector (DataFrame ensures consistent column order)
    features_df = pd.DataFrame([input_data], columns=model_columns)
    
    # Apply the scaler (NOTE: assumes the scaler was trained on ALL these columns)
    scaled_array = scaler.transform(features_df)

    # CRITICAL FIX: Convert the scaled NumPy array back into a DataFrame 
    # using the original column names to prevent the UserWarning.
    final_features_df = pd.DataFrame(scaled_array, columns=model_columns)

    return final_features_df

# --- STREAMLIT UI LAYOUT ---

st.title("🚢 Titanic Survival Prediction Model")
st.markdown("Enter the passenger details below to predict their survival outcome based on a Decision Tree model.")

if model is None:
    st.stop() # Stop execution if model loading failed

# Create the form for user input
with st.form("titanic_form"):
    
    # Input Fields
    col1, col2 = st.columns(2)

    with col1:
        # Pclass
        pclass = st.selectbox(
            "Passenger Class (Pclass)", 
            options=[1, 2, 3],
            format_func=lambda x: f"{x} ({'First' if x==1 else 'Second' if x==2 else 'Third'} Class)",
            help="1st Class: Highest survival rate (e.g., 1). 3rd Class: Lowest survival rate (e.g., 3)."
        )

        # SibSp
        sibsp = st.number_input(
            "Siblings / Spouses Aboard (SibSp)", 
            min_value=0, 
            max_value=8, 
            value=0,
            step=1,
            help="The number of siblings or spouses traveling with the passenger. Example: 1"
        )

        # Fare
        fare = st.number_input(
            "Ticket Fare ($)", 
            min_value=0.0, 
            value=32.0, 
            step=1.0,
            format="%.2f",
            help="Ticket price. Higher fare is strongly correlated with 1st class. Example: 51.23"
        )

    with col2:
        # Sex
        sex = st.selectbox(
            "Sex (Gender)", 
            options=['female', 'male'],
            help="Women had the highest priority for lifeboats (Women First). Example: female"
        )

        # Parch
        parch = st.number_input(
            "Parents / Children Aboard (Parch)", 
            min_value=0, 
            max_value=6, 
            value=0,
            step=1,
            help="The number of parents or children traveling with the passenger. Example: 2"
        )

        # Embarked
        embark_town = st.selectbox(
            "Port of Embarkation", 
            options=['Southampton', 'Cherbourg', 'Queenstown'],
            help="C = Cherbourg, Q = Queenstown, S = Southampton. Example: Southampton"
        )

    # Submission Button
    submitted = st.form_submit_button("Predict Survival Outcome")

# --- PREDICTION LOGIC ---

if submitted:
    # Gather all input data into a single dictionary
    input_data = {
        'pclass': pclass,
        'sex': sex,
        'sibsp': sibsp,
        'parch': parch,
        'fare': fare,
        'embark_town': embark_town
    }

    try:
        # 1. Prepare data for the model
        input_vector = get_model_input_vector(input_data, model_columns)
        
        # 2. Make the prediction
        # Pass the DataFrame to the model.predict() call
        prediction_result = model.predict(input_vector)[0]
        
        # 3. Interpret and display the result
        
        if prediction_result == 1:
            st.success("## 🎉Survived!")
            st.balloons()
            st.markdown(
                """
                <div style='padding: 10px; border-radius: 8px; background-color: #e6ffe6; border: 1px solid #66cc66;'>
                    <p style='font-size: 1.1em; color: #1a531a;'>
                        Based on the features provided, the model predicts that this passenger would have survived the disaster.
                    </p>
                </div>
                """, unsafe_allow_html=True
            )
            
        else: # prediction_result == 0
            st.error("## 💔Died")
            st.markdown(
                """
                <div style='padding: 10px; border-radius: 8px; background-color: #ffe6e6; border: 1px solid #cc6666;'>
                    <p style='font-size: 1.1em; color: #531a1a;'>
                        Based on the features provided, the model predicts that this passenger would have perished in the disaster.
                    </p>
                </div>
                """, unsafe_allow_html=True
            )

    except Exception as e:
        st.error(f"An unexpected error occurred during prediction: {e}")


# --- SIDEBAR (How to use and data example) ---

st.sidebar.title("App Guide & Data Input")
st.sidebar.markdown(
    """
    This application uses a pre-trained **Decision Tree Classifier** to predict the survival outcome of a Titanic passenger based on 
    key socioeconomic and travel details.
    """
)
st.sidebar.divider()
st.sidebar.subheader("Example Input Values:")

st.sidebar.markdown(
    """
    * **High Survival Chance (Wealthy Woman, Pclass 1):**
        * **Pclass:** 1
        * **Sex:** female
        * **Fare:** 512.30
        * **SibSp/Parch:** 0/0
    * **Low Survival Chance (Poor Man, Pclass 3):**
        * **Pclass:** 3
        * **Sex:** male
        * **Fare:** 7.89
        * **SibSp/Parch:** 0/0
    """
)
