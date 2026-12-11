from tool import read, feat, preprocess
import os
import numpy as np
import matplotlib.pyplot as plt
import gc

signal_path = "../proof_of_concept/labels"
#signal_path = "./tissue_interaction"
metadata_path = "./groundtruth.csv"
#metadata_path = "./groundtruth_tissue.csv"
#filenames = sorted([os.path.join(signal_path,f) for f in os.listdir(signal_path) if (f.endswith('.wav') and "short" in f and "right" in f)])
filenames = sorted([os.path.join(signal_path,f) for f in os.listdir(signal_path) if f.endswith('.wav')])
metadata = read.read_metadata(metadata_path, from_app=False)
try:
    print(metadata["labels"].unique())
except KeyError:
    print(metadata["label"].unique())

###### Filter Labels ##################
#correct_labels = ["In", "Out", "approaching","retracting","plug","unplug"]
#metadata = metadata[metadata['labels'].isin(correct_labels)]
#print(metadata)
####################################################

######## Find the largest segment ##################
metadata["duration"] = metadata['end'] - metadata['start']
max_dur = metadata["duration"].max()
print(f"Largest segment duration: {max_dur:.3f} s")
print(f"Mean segment duration: {metadata['duration'].mean():.3f} s")
print(f"Median segment duration: {metadata['duration'].median():.3f} s")
print(f"Min segment duration: {metadata['duration'].min():.3f} s")
####################################################
meta1 = metadata.copy()
meta1 = meta1.reset_index(drop=True)


###### Centering segments ##################
for i, row in meta1.iterrows():
    filename = row['filename']
    t_start = row['start']
    t_end = row['end']
    signal, fs = read.read_signal(os.path.join(signal_path, filename))
    t1, t2, t3 = preprocess.recenter_interval_center_cwt(signal, fs, t_start, t_end, f_min=100, f_max=2500)
    meta1.at[i,'t1'] = t1
    meta1.at[i,'t2'] = t2
    meta1.at[i,'t3'] = t3
    print(f"Processed {i+1}/{len(meta1)}: {filename}")  

# Save the updated metadata
meta1.to_csv("groundtruth_centered_cwt.csv", index=False)
#meta1.to_csv("groundtruth_tissue_centered_cwt.csv", index=False)
####################################################