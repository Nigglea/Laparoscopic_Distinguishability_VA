import numpy as np
import pandas as pd

# ================= CONFIG =================
merged_path = "../annotations/groundtruth_merged_labels.csv"
extended_path = "../annotations/groundtruth_extended.csv"
subset_path = "../annotations/groundtruth_ieee_access.csv"
availability_path = "availability_ieee_access.csv"
n_per_action = 100
seed = 42

d = pd.read_csv(merged_path)
fn = d["filename"].str.lower()

# ================= METADATA =================
d["instrument"] = np.select(
    [fn.str.contains("scissor"), fn.str.contains("grasper"),
     fn.str.contains("palpation"), fn.str.contains("coagulating")],
    ["scissor", "grasper", "grasper", "grasper"], default="unknown")

d["manufacturer"] = np.where(fn.str.contains("olympus"), "Olympus", "Karl Storz")

d["material"] = np.select(
    [fn.str.contains("c-string"), fn.str.contains("string"), fn.str.contains("foam"),
     fn.str.contains("teflon"), fn.str.contains("s-tissue"), fn.str.contains("coagulating")],
    ["cotton thread", "surgical suture", "foam", "PTFE tape", "synthetic tissue", "porcine liver"],
    default="none")

fecha = d["filename"].str.extract(r"^(\d{8})-")[0]
d["recording_date"] = pd.to_datetime(fecha, format="%Y%m%d", errors="coerce").dt.date

# sesion de transito y actuacion libre (Karl Storz, tasks 1, 2 y 5), sin fecha en el nombre
sesion_ks = fn.str.contains(r"-ks-task[125]-") & ~fn.str.contains("olympus")
d.loc[sesion_ks, "recording_date"] = pd.Timestamp("2025-08-07").date()

# coagulacion: diciembre 2025, dia exacto desconocido
d["recording_date"] = d["recording_date"].astype("object")
d.loc[fn.str.contains("coagulating"), "recording_date"] = "2025-12"

# ================= ACCIONES DEL PAPER =================
lab = d["label"]
ks = d["manufacturer"] == "Karl Storz"
grasper_ks = ks & (d["instrument"] == "grasper")
scissor_ks = ks & (d["instrument"] == "scissor")

reglas = [
    (grasper_ks & (lab == "in"), "in"),
    (grasper_ks & (lab == "out"), "out"),
    (grasper_ks & (lab == "approaching"), "approach"),
    (grasper_ks & (lab == "retracting"), "retract"),
    (grasper_ks & (lab == "grasper_open"), "grasp-open-free"),
    (grasper_ks & (lab == "grasper_close"), "grasp-close-free"),
    (scissor_ks & (lab == "scissors_open"), "cut-open-free"),
    (scissor_ks & (lab == "scissors_close"), "cut-close-free"),
    (lab == "palpating", "palp"),
    (lab == "coagulating", "coag"),
    (lab == "grasper-open-tissue", "grasp-open"),
    (lab == "grasper-close-tissue", "grasp-close"),
    (scissor_ks & (lab == "close-scissor-tissue") & (d["material"] == "foam"), "cut-foam"),
    (scissor_ks & (lab == "close-scissor-tissue") & (d["material"] == "PTFE tape"), "cut-teflon"),
    (scissor_ks & (lab == "close-scissor-tissue") & (d["material"] == "cotton thread"), "cut-string"),
]
d["action"] = np.select([r[0] for r in reglas], [r[1] for r in reglas], default="")

# ================= SUBCONJUNTO 100 POR ACCION =================
candidatos = d[d["action"] != ""]
subset = (candidatos.groupby("action", group_keys=False)
          .apply(lambda g: g.sample(n=n_per_action, random_state=seed)))
d["ieee_access_subset"] = d.index.isin(subset.index)

# ================= GUARDAR =================
d.to_csv(extended_path, index=False)
subset = d[d["ieee_access_subset"]].sort_values(["action", "filename", "start"])
subset.to_csv(subset_path, index=False)

avail = (candidatos.groupby(["action", "filename"]).size().rename("available").to_frame()
         .join(subset.groupby(["action", "filename"]).size().rename("selected"))
         .fillna(0).astype(int).reset_index())
avail.to_csv(availability_path, index=False)

print("Extendido:", d.shape)
print("Subconjunto:", subset.shape)
print(pd.concat([candidatos["action"].value_counts().rename("disponibles"),
                 subset["action"].value_counts().rename("seleccionados")], axis=1).sort_index())
