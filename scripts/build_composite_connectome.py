"""13-node connectome for the ENIGMA-PD composites from the raw IIT streamline counts.

The raw 88 x 88 IIT matrix (node order as in notebooks/create-connectome/connectome_create.ipynb)
is grouped into the bilateral composites of ``build_enigma_composites.py``: streamline counts are
summed over every pair of member regions (both hemispheres), within-group edges (the diagonal)
dropped, then log1p and row-normalised (rows sum to 1), as the 82-node K. No kNN sparsification:
with 13 nodes kNN-8 would keep nearly every edge. Lateral ventricles, cerebellum, medulla, fornix
and optic tracts are not nodes (ventricles stay disconnected in the model, as before).

Usage: python scripts/build_composite_connectome.py <IIT_connectivity_matrix.txt> <out.csv>
"""
import sys

import numpy as np
import pandas as pd

from build_enigma_composites import LOBES, SUBCORTICAL

DK = ("bankssts caudalanteriorcingulate caudalmiddlefrontal cuneus entorhinal fusiform inferiorparietal "
      "inferiortemporal isthmuscingulate lateraloccipital lateralorbitofrontal lingual medialorbitofrontal "
      "middletemporal parahippocampal paracentral parsopercularis parsorbitalis parstriangularis pericalcarine "
      "postcentral posteriorcingulate precentral precuneus rostralanteriorcingulate rostralmiddlefrontal "
      "superiorfrontal superiorparietal superiortemporal supramarginal frontalpole temporalpole "
      "transversetemporal insula").split()
SUB = "Thalamus-Proper Caudate Putamen Pallidum Hippocampus Amygdala Accumbens-area".split()
NAMES = ([f"ctx-lh-{r}" for r in DK] + ["Left-Cerebellum-Cortex"] + [f"Left-{r}" for r in SUB]
         + [f"Right-{r}" for r in SUB] + [f"ctx-rh-{r}" for r in DK] + ["Right-Cerebellum-Cortex",
         "Axial-section-through-medulla", "Fornix-body", "Left-optic-tract", "Right-optic-tract"])


def group_of(name):
    if name.startswith("ctx-"):
        region = name[7:]
        return next(f"{lobe}_comp" for lobe, regions in LOBES.items() if region in regions)
    for key, sub in SUBCORTICAL.items():
        if name in (f"Left-{sub}", f"Right-{sub}"):
            return f"{key}_comp"
    return None


def main(src, out):
    M = np.loadtxt(src)
    assert M.shape == (88, 88) == (len(NAMES), len(NAMES)) and np.allclose(M, M.T)
    nodes = [c for c in (f"{k}_comp" for k in list(LOBES) + list(SUBCORTICAL)) if c != "lateral-ventricle_comp"]
    G = np.zeros((len(NAMES), len(nodes)))
    for i, n in enumerate(NAMES):
        g = group_of(n)
        if g is not None:
            G[i, nodes.index(g)] = 1.0
    S = G.T @ M @ G                       # summed streamlines between groups
    np.fill_diagonal(S, 0.0)
    L = np.log1p(S)
    K = L / L.sum(axis=1, keepdims=True)
    assert np.all(L.sum(axis=1) > 0)
    pd.DataFrame(K, index=nodes, columns=nodes).to_csv(out)
    print(f"{len(nodes)} nodes, {int((S > 0).sum() // 2)} / {len(nodes) * (len(nodes) - 1) // 2} edges nonzero -> {out}")
    print(pd.DataFrame(S, index=nodes, columns=nodes).astype(int).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:3])
