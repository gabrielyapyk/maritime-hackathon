import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, classification_report
import joblib

# Step 1: Load the Dataset
data = pd.read_csv('Integrated_Dataset_with_Average_Severity_New.csv')

# Step 2: Handle Missing Data
# Fill missing text with "unknown" and numerical with 0
for col in data.columns:
    if data[col].dtype == 'object' or data[col].dtype == 'str':
        data[col] = data[col].fillna('unknown')  # Default for categorical
    else:
        data[col] = data[col].fillna(0)  # Default for numerical

# Step 3: Prepare Features and Target
X = data.drop(columns=['average_severity'], errors='ignore')
y = data['average_severity']

# Step 4: Split Data into Training and Test Sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 5: Define Preprocessing Steps
text_features = ['def_text']
numerical_features = X.select_dtypes(include=['float64', 'int64']).columns.tolist()
categorical_features = X.select_dtypes(include=['object']).columns.difference(text_features).tolist()

preprocessor = ColumnTransformer(
    transformers=[
        ('text', TfidfVectorizer(stop_words='english', max_features=5000), 'def_text'),
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ]
)

# Step 6: Build the Model Pipeline
model_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
])

# Step 7: Train the Model
model_pipeline.fit(X_train, y_train)

# Step 8: Predict the Average Severity
y_pred = model_pipeline.predict(X_test)

# Step 9: Evaluate the Regression Model
mse = mean_squared_error(y_test, y_pred)
print(f"Mean Squared Error: {mse}")

# Step 10: Convert Predicted Average Severity to Labels
conditions = [
    y_pred <= 1.49,
    (y_pred >= 1.5) & (y_pred <= 2.49),
    y_pred >= 2.5
]
labels = ['Low', 'Medium', 'High']
predicted_labels = pd.cut(y_pred, bins=[-float('inf'), 1.49, 2.49, float('inf')], labels=labels)

# Convert Actual Values to Labels for Evaluation
actual_labels = pd.cut(y_test, bins=[-float('inf'), 1.49, 2.49, float('inf')], labels=labels)

# Step 11: Evaluate Classification Performance
print("Classification Report:")
print(classification_report(actual_labels, predicted_labels))

# Step 12: Save the Model
joblib.dump(model_pipeline, 'psc_severity_model.pkl')

# Step 13: Usage Example
def predict_severity(input_data):
    """Predict average severity for new data and convert it to a label."""
    # Ensure all expected columns are present
    expected_columns = X.columns  # Columns from the training data
    input_df = pd.DataFrame([input_data])

    # Add missing columns with default values
    for col in expected_columns:
        if col not in input_df:
            input_df[col] = "unknown" if col in categorical_features else 0  # Default for numerical

    # Predict average severity
    average_severity = model_pipeline.predict(input_df)[0]

    # Convert to label
    if average_severity <= 1.49:
        return 'Low'
    elif 1.5 <= average_severity <= 2.49:
        return 'Medium'
    else:
        return 'High'

# Example Usage
example_input = {
    'def_text': "PscInspectionId: 1689541Deficiency/Finding: Personal equipment for fire safety - Specific extrinsic safe radios for fire squad not as appropriate Description Overview: To be rectified before departure Immediate Causes: UNKNOWN Root Cause Analysis: Inadequate Tools / Equipment: Practical usage during fire drill revealed that the current VHF radios are not powerful enough to reach all areas on board when communicating from the bridge. Interpretation of standards: The quoted SOLAS regulation does not state what frequency band the fire-fighter radios should be working on. ITU is specifying only which frequencies are to be used for on board purposes which is regulated for UHF and VHF on board. However, several industry publications are recommending the use of UHF to obtain the maximum coverage on board a vessel. QUOTE 10.4 Fire-fighter's communication For ships constructed on or after 1 July 2014, a minimum of two two-way portable radiotelephone apparatus for each fire party for fire-fighter's communication shall be carried on board. Those two-way portable radiotelephone apparatus shall be of an explosion-proof type or intrinsically safe. Ships constructed before 1 July 2014 shall comply with the requirements of this paragraph not later than the first survey after 1 July 2018. UNQUOTE Corrective Action: RECTIFIED: Four new UHF handheld marine radio ENTEL DT885FF were delivered on board on 09.03.2023. These radios follow latest regulation MED/5.20 as well as European ATEX directive. Preventive Action: This observation was shared with the rest of the fleet in order to verify that the Fire Fighting radios of the remaining fleet are in compliance with the latest rules as well as regulation and are sufficiently powered to use inside the whole vessel. Deficiency Code: 07111 Detainable Deficiency: No",
    'age': 20.681724845995900,
    'VesselGroup': "Offshore",
    'PortId': 4675,
    'PscAuthorityId': 7,
    'deficiency_code': 7111,  # Placeholder value
    'username': "unknown"    # Placeholder value
    # Add other necessary fields with placeholders as required
}
print("Predicted Severity Label2:", predict_severity(example_input))
'''
# Step 14: Load New Dataset
new_data = pd.read_csv('psc_severity_test.csv')

# Step 15: Handle Missing Data in the New Dataset
expected_columns = X.columns  # Get the columns expected by the model pipeline
for col in expected_columns:
    if col not in new_data.columns:
        # Add missing columns with default values
        if col in categorical_features:
            new_data[col] = "unknown"  # Default for categorical
        else:
            new_data[col] = 0  # Default for numerical

# Step 16: Predict Average Severity for the New Dataset
predicted_severity = model_pipeline.predict(new_data)

# Step 17: Convert Predicted Severity to Labels
predicted_labels = pd.cut(predicted_severity, bins=[-float('inf'), 1.49, 2.49, float('inf')], labels=['Low', 'Medium', 'High'])

# Step 18: Save Predictions to a New CSV File
new_data['predicted_severity'] = predicted_severity
new_data['predicted_label'] = predicted_labels

output_file = 'psc_severity_test_with_predictions.csv'
new_data.to_csv(output_file, index=False)
print(f"Predictions saved to {output_file}")
'''