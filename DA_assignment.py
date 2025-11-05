import os
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt

# Root directory where WESAD folder exists
root_dir = "C:/assignment/WESAD"

# Output folder for cleaned files
output_dir = os.path.join(root_dir, "Cleaned_Files")
os.makedirs(output_dir, exist_ok=True)

def butter_lowpass_filter(data, cutoff=0.05, order=3):
    b, a = butter(order, cutoff)
    return filtfilt(b, a, data)

# List all subject folders (S2, S3, S4, ...)
subjects = [f for f in os.listdir(root_dir) if f.startswith("S")]

for subj in subjects:
    pkl_path = os.path.join(root_dir, subj, f"{subj}.pkl")
    if not os.path.exists(pkl_path):
        continue

    print(f"\nProcessing subject: {subj}")
    
    # FIX: Load pickle file with correct encoding
    with open(pkl_path, "rb") as file:
        data = pickle.load(file, encoding='latin1')

    signals = data["signal"]["chest"]

    # Clean ECG, EDA, and EMG
    for signal_name in ["ECG", "EDA", "EMG"]:
        if signal_name not in signals:
            continue

        df = pd.DataFrame(signals[signal_name], columns=[signal_name])

        # Interpolation for missing values
        df = df.interpolate()

        # Rolling mean smoothing
        df[signal_name] = df[signal_name].rolling(window=5, min_periods=1).mean()

        # Butterworth low-pass filter
        df[signal_name] = butter_lowpass_filter(df[signal_name])

        # Outlier removal using IQR
        Q1 = df[signal_name].quantile(0.25)
        Q3 = df[signal_name].quantile(0.75)
        IQR = Q3 - Q1
        df = df[(df[signal_name] >= Q1 - 1.5 * IQR) & (df[signal_name] <= Q3 + 1.5 * IQR)]

        # Save cleaned data
        cleaned_path = os.path.join(output_dir, f"{subj}_{signal_name}_cleaned.csv")
        df.to_csv(cleaned_path, index=False)

        # Plot cleaned signal
        plt.figure(figsize=(8, 3))
        plt.plot(df[signal_name], color="green")
        plt.title(f"{subj} - {signal_name} After Cleaning")
        plt.tight_layout()
        plt.show()

print("\n✅ Data Cleaning Completed for All Subjects (ECG, EDA, EMG).")
print(f"Cleaned files saved in: {output_dir}")
