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
from pathlib import Path

# %% Input sequences
gvpa = "AVEKTNSSSSLAEVIDRILDKGIVIDAWVRVSLVGIELLAIEARIVIASVETYLKYAEAVGLTQSAAVPA"
uroc_c = "MISLMAKIRQEHQSIAEKVAELSLETREFLSVTTAKRQEQAEKQAQELQAFYKDLQETSKSKWKQAFNATAVVRHMRKQELLAFHKELQETSQQFLSATAQARIAQAEKQAQELLAFRQDLFVSIFGGGGGSGGGGSDQLTEEQIAEFKEEFSLFDKDGDGTITTKELGTVMRSLGQNPTEAELQDMINEVAADGDGTIDFPEFLTMMARKMKYRDTEEEIREAFGVFDKDGNGYISAAELRHVMTNLGEKLTDEEVDEMIREADIDGDGQVNYEEFVQMMTAKTSGS"

# %% Load and setup model

device = None
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

checkpoint = OA_DM_38M()
model, collater, tokenizer, scheme = checkpoint
model = model.to(device)

client = ESMC.from_pretrained("esmc_300m").to(device)

# %%


def get_esm_embeddings_batch(sequences, client, batch_size=32):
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


def generate_linkers(input_seq, length, num_seqs):
    """
    Generate diverse linker sequences between GVPA and UROC-C domains.

    Args:
        input_seq (str): Input sequence to generate linker sequences from
            with N as residues to demask
        length (int): Length of linker sequence to generate
        num_seqs (int): Number of sequences to generate initially

    Returns:
        list: List of diverse linker sequences
    """
    # Create fusion sequence with N's as placeholder

    # Find the longest contiguous substring of N's
    start_idx = None
    end_idx = None
    curr_start = None
    curr_len = 0
    max_len = 0

    for i in range(len(input_seq)):
        if input_seq[i] == "N":
            if curr_start is None:
                curr_start = i
            curr_len += 1
            if curr_len > max_len:
                max_len = curr_len
                start_idx = curr_start
                end_idx = i + 1
        else:
            curr_start = None
            curr_len = 0

    if end_idx is None and start_idx is not None:
        end_idx = len(input_seq)

    a_c_fusion = input_seq

    # Generate sequences
    generated_idrs = set()
    for i in trange(num_seqs * 5):
        sample, entire_sequence, generated_idr = inpaint_simple(
            model, a_c_fusion, start_idx, end_idx, tokenizer=tokenizer, device=device
        )
        generated_idrs.add(generated_idr)

    generated_idr_list = list(generated_idrs)

    # Sample diverse sequences
    embeddings = get_esm_embeddings_batch(generated_idr_list, client)

    sampled_indices = farthest_point_sampling(
        embeddings.detach().cpu().numpy(), num_seqs
    )

    final_linkers = [generated_idr_list[i] for i in sampled_indices]

    return final_linkers


# %%

num_seqs = 30
for length in [5, 7, 12, 17, 20, 25, 30, 35, 40, 45, 50]:
    final_linkers = generate_linkers(gvpa + "N" * length + uroc_c, length, num_seqs)

    # Save linkers to fasta file
    output_dir = Path(f"A_C_fusion_lib/length_{length}_linkers")
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / f"linkers.fasta_length_{length}", "w") as f:
        for i, linker in enumerate(final_linkers):
            f.write(f">{i + 1}_length_{length}\n")
            f.write(f"{linker}\n")

# %%
