#!/usr/bin/env python
# coding: utf-8

# %% Import packages
import torch
import numpy as np
from evodiff.pretrained import OA_DM_38M
from evodiff.conditional_generation import inpaint_simple
from tqdm import tqdm, trange
from esm.models.esmc import ESMC
from esm.sdk.api import ESMProtein, LogitsConfig
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from Bio.SeqUtils.ProtParam import ProteinAnalysis
import peptides

# %% Input sequences
gvpa = "AVEKTNSSSSLAEVIDRILDKGIVIDAWVRVSLVGIELLAIEARIVIASVETYLKYAEAVGLTQSAAVPA"
uroc_c = "MISLMAKIRQEHQSIAEKVAELSLETREFLSVTTAKRQEQAEKQAQELQAFYKDLQETSKSKWKQAFNATAVVRHMRKQELLAFHKELQETSQQFLSATAQARIAQAEKQAQELLAFRQDLFVSIFGGGGGSGGGGSDQLTEEQIAEFKEEFSLFDKDGDGTITTKELGTVMRSLGQNPTEAELQDMINEVAADGDGTIDFPEFLTMMARKMKYRDTEEEIREAFGVFDKDGNGYISAAELRHVMTNLGEKLTDEEVDEMIREADIDGDGQVNYEEFVQMMTAKTSGS"

# %% Set hyperparameters
length = 20  # length in residues
NUM_SEQS = 100

# %% Load and setup model
checkpoint = OA_DM_38M()
model, collater, tokenizer, scheme = checkpoint
model = model.to("mps")

a_c_fusion = gvpa + length * "N" + uroc_c

start_idx = len(gvpa)
end_idx = start_idx + length

# %% Generate sequences
generated_idrs = set()

for i in trange(NUM_SEQS):
    sample, entire_sequence, generated_idr = inpaint_simple(
        model, a_c_fusion, start_idx, end_idx, tokenizer=tokenizer, device="mps"
    )
    generated_idrs.add(generated_idr)

print(len(generated_idrs))
print(generated_idrs)

# %% Convert to list and filter
generated_idr_list = list(generated_idrs)
filtered_linkers = generated_idr_list

# %% Setup ESM embeddings
device = "mps"
client = ESMC.from_pretrained("esmc_300m").to(device)


def get_esm_embeddings_batch(sequences, batch_size=32):
    """
    Function to collect embedding vectors from ESM model

    INPUTS:
    - sequences (list): List of protein sequences

    OUTPUTS:
    - embeddings: List of embedding vectors for input sequences
    """
    embeddings = []

    print(f"Getting embeddings for {len(sequences)} sequences")
    for seq in trange(len(sequences)):
        protein = ESMProtein(sequence=sequences[seq])
        protein_tensor = client.encode(protein)
        logits_output = client.logits(
            protein_tensor, LogitsConfig(sequence=True, return_embeddings=True)
        )

        # Mean pool across sequence dimension (dim=1)
        pooled_embeddings = torch.mean(logits_output.embeddings, dim=1)
        embeddings.append(pooled_embeddings)

    return torch.stack(embeddings, dim=1).squeeze(0)


# %% Get and normalize embeddings
embeddings = get_esm_embeddings_batch(filtered_linkers)

norms = torch.norm(embeddings, dim=1)
print("Norms of embeddings:", norms[:10])
print("Mean norm:", torch.mean(norms))
print("Std norm:", torch.std(norms))

normed_embeddings = embeddings / norms.unsqueeze(1)

print("Norms of normed embeddings:", torch.norm(normed_embeddings, dim=1)[:10])
print(
    "Mean norm of normed embeddings:", torch.mean(torch.norm(normed_embeddings, dim=1))
)
print("Std norm of normed embeddings:", torch.std(torch.norm(normed_embeddings, dim=1)))

embeddings = normed_embeddings.cpu().detach().numpy()

# %% PCA visualization
pca = PCA(n_components=2)
embeddings_pca = pca.fit_transform(embeddings)

print("Explained variance ratio:", pca.explained_variance_ratio_)
print("Total variance explained:", sum(pca.explained_variance_ratio_))
print("Shape of PCA-reduced embeddings:", embeddings_pca.shape)

plt.figure(figsize=(10, 8))
plt.scatter(embeddings_pca[:, 0], embeddings_pca[:, 1], alpha=0.5)
plt.xlabel("First Principal Component")
plt.ylabel("Second Principal Component")
plt.title("PCA Visualization of Protein Embeddings")
plt.grid(True)
plt.show()

embeddings = embeddings_pca


# %% Define sampling function
def farthest_point_sampling(X, k, seed=0):
    """
    X: (n, d) embeddings. We'll L2-normalize inside.
    Returns: indices of k diverse points.
    """
    rng = np.random.default_rng(seed)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)

    n = X.shape[0]
    start = rng.integers(n)
    chosen = [start]

    # track min distance to the chosen set (cosine distance = 1 - dot)
    min_dist = 1 - (X @ X[start][:, None]).squeeze()  # (n,)
    min_dist[start] = -np.inf

    for _ in range(1, k):
        i = np.argmax(min_dist)
        chosen.append(i)
        # update with distance to the newly added point, take the minimum
        new_dist = 1 - (X @ X[i][:, None]).squeeze()
        min_dist = np.minimum(min_dist, new_dist)
        min_dist[chosen] = -np.inf
    return np.array(chosen)


# %% Sample diverse points and save
points = farthest_point_sampling(embeddings, 30)
print(points)

final_linkers = [filtered_linkers[i] for i in points]

with open("final_linkers.fasta", "w") as f:
    for i, seq in enumerate(final_linkers):
        f.write(f">linker_{i + 1}\n{seq}\n")

# %% Analyze properties
for i, linker in enumerate(final_linkers):
    analysis = ProteinAnalysis(linker)
    peptide = peptides.Peptide(linker)
    print(
        f"Linker {i + 1}:\nGRAVY: {analysis.gravy()} PI: {analysis.isoelectric_point()} Instability Index: {analysis.instability_index()} Aliphatic Index: {peptide.aliphatic_index()}"
    )

# %% Plot pI distribution
pIs = []
linker_nums = []
for i, linker in enumerate(final_linkers):
    analysis = ProteinAnalysis(linker)
    pIs.append(analysis.isoelectric_point())
    linker_nums.append(i + 1)

pIs_sorted, linker_nums_sorted = zip(*sorted(zip(pIs, linker_nums)))

plt.figure(figsize=(10, 8))
plt.bar(range(len(pIs_sorted)), pIs_sorted)
plt.xticks(
    range(len(pIs_sorted)), [f"Linker {n}" for n in linker_nums_sorted], rotation=45
)
plt.ylabel("Isoelectric Point (pI)")
plt.title("Linkers Sorted by Isoelectric Point")
plt.tight_layout()
plt.show()

print("\nLinkers sorted by pI:")
for i, (pi, num) in enumerate(zip(pIs_sorted, linker_nums_sorted)):
    print(f"Linker {num}: {pi:.2f}")
