# Heart Disease Prediction — Streamlit deployment

## Files required in the GitHub repository root
- `app.py`
- `requirements.txt`
- `heart_disease_prediction_model.pkl`

## Deploy
1. Create a GitHub repository.
2. Upload all three files to the repository root.
3. Open https://share.streamlit.io/ and sign in with GitHub.
4. Choose **Create app**.
5. Select the repository, branch, and `app.py` as the main file.
6. Deploy and wait for the build to finish.

## Important model compatibility note
The supplied model was created with scikit-learn 1.6.1. The requirements file pins
scikit-learn to 1.6.1 to match the model's training environment. Do not upgrade
scikit-learn without retraining and re-exporting the model.

## Educational-use notice
This application is an academic machine-learning demonstration, not a medical
diagnostic device. Its output must not be used for medical decisions.
