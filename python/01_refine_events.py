from tool import read, preprocess
import os

signal_path = "../data"
metadata_path = "../annotations/groundtruth_merged_labels.csv"
filenames = sorted([os.path.join(signal_path,f) for f in os.listdir(signal_path) if f.endswith('.wav')])
metadata = read.read_metadata(metadata_path, from_app=False)
try:
    print(metadata["labels"].unique())
except KeyError:
    print(metadata["label"].unique())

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
    t1, t2, t3 = preprocess.recenter_interval_center_cwt(signal, fs, t_start, t_end, f_min=100, f_max=2500, q=0.01)
    meta1.at[i,'t1'] = t1
    meta1.at[i,'t2'] = t2
    meta1.at[i,'t3'] = t3
    print(f"Processed {i+1}/{len(meta1)}: {filename}")  

# Save the updated metadata
meta1.to_csv("groundtruth_centered_cwt.csv", index=False)
####################################################