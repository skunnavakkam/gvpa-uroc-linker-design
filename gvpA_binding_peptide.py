# %% viewing the gv shell with py3dmol

import py3Dmol
from pathlib import Path

# make sure the file is where you think it is
assert Path("8gbs.cif").exists(), "Couldn't find 8gbs.cif in the current directory."

with open("8gbs.cif", "r") as f:
    cif_text = f.read()

view = py3Dmol.view(width=800, height=600)
view.addModel(cif_text, "cif")  # tell it the format explicitly
view.setStyle({"cartoon": {"color": "spectrum"}})
view.zoomTo()
view.show()

# %%

# We want to design a protein that on it's N-terminus has high affinity for the upper alpha-helix domain of gvpA

# In addition, we want weak affinity for the remaining portion of this protein

# we then want a CBP + Cam hybrid

# %%


# %%
