# PCA and qPCA experiments

This mini project shows classical PCA and an **idealized simulation** of
quantum PCA using scikit-learn's Iris, Wine, and Digits datasets. Iris has 150
samples and 4 numeric features, Wine has 178 samples and 13 features, and
Digits has 1,797 samples and 64 pixel features. Class labels are used only to
color the classical PCA plot; they are not PCA inputs. Wine features are
standardized to zero mean and unit variance because their scales differ. The
covariance matrix is centered and normalized to trace one when used as a
quantum density matrix.

The quantum steps are small-matrix simulations in NumPy, not quantum hardware
or a full quantum circuit. The QPE experiment evaluates the finite-register
phase probabilities exactly. It does not model gate noise, state preparation,
or QRAM.

## 1. Set up the project

From the repository root, create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

In VS Code, select `.venv` as the Python interpreter (`Python: Select
Interpreter`) so the editor and terminal use the same dependencies.
Experiment commands default to Iris; use `--dataset wine` or
`--dataset digits` to select another dataset.

Run the test suite:

```bash
python -m unittest discover -s tests -v
```

## 2. Experiment 1 — classical PCA

```bash
python experiments/01_classical_pca.py --dataset iris
python experiments/01_classical_pca.py --dataset wine
python experiments/01_classical_pca.py --dataset digits
```

The script prints the covariance eigenvalues, explained-variance ratios, and
how many times more variance PC1 explains than PC2. Iris and Wine save a
combined scatter-and-bar figure in their dataset folders. Digits saves two
separate figures: a square PC1/PC2 scatter plot at
`experiments/figures/digits_dataset/digits_classical_pca.png` and a landscape
explained-variance chart at
`experiments/figures/digits_dataset/digits_explained_variance.png`. The scatter
contains all 1,797 images, colored by digit label. In the landscape chart,
the principal components run along the x-axis.

## 3. Experiment 2 — density-matrix exponentiation

```bash
python experiments/02_density_matrix_exponentiation.py --dataset iris
python experiments/02_density_matrix_exponentiation.py --dataset wine
python experiments/02_density_matrix_exponentiation.py --dataset digits
```

The selected dataset's covariance density matrix is evolved using repeated
partial swaps. The script compares the result with ideal matrix evolution at
several copy counts and saves a dataset-specific figure under
`experiments/figures/<dataset>_dataset/`. More copies should reduce the
trace-distance error; here, one simulated copy corresponds to one partial-swap
step.

## 4. Experiment 3 — quantum phase estimation

```bash
python experiments/03_quantum_phase_estimation.py --dataset iris
python experiments/03_quantum_phase_estimation.py --dataset wine
python experiments/03_quantum_phase_estimation.py --dataset digits
```

The experiment estimates the normalized covariance eigenvalues using an
eight-qubit phase register. The plot separates two views: the upper panel
shows QPE resolution conditioned on each eigenstate (so every eigenvalue is
visible), while the lower, log-scale panel shows the actual mixed-state output,
where outcomes are weighted by their eigenvalues. Dashed lines mark exact
eigenvalues. The figure is saved under
`experiments/figures/<dataset>_dataset/`. Each table row is conditioned on one
exact eigenstate; this isolates finite-register QPE error. The chosen
evolution time keeps every phase below one full turn to avoid aliasing.
For Digits' 64 eigenstates, the conditional distributions are shown as a
heatmap instead of an overcrowded 64-curve legend.

## 5. Experiment 4 — accuracy and spectrum shape

```bash
python experiments/04_accuracy.py --dataset iris
python experiments/04_accuracy.py --dataset wine
python experiments/04_accuracy.py --dataset digits
```

This compares synthetic spectra (well-separated, close, and with a small
tail) plus the selected dataset's actual spectrum, across different counting
register sizes. It prints the grid spacing and maximum eigenvalue error and
saves its plot under `experiments/figures/<dataset>_dataset/`. A small
eigenvalue can be hard to resolve even when the dominant eigenvalue is
estimated well; close eigenvalues need a finer phase grid to distinguish.

## 6. Experiment 5 — resource comparison

```bash
python experiments/05_resources.py --dataset iris
python experiments/05_resources.py --dataset wine
python experiments/05_resources.py --dataset digits
python experiments/05_resources.py --dataset both
python experiments/05_resources.py --dataset all
```

This prints the classical dense-PCA dimensions and simulated QPE/DME resource
counts for the selected dataset, together with rough arithmetic-operation
proxies for dense PCA and randomized top-\(k\) SVD. These complexity proxies
are shown beside the quantum copies/qubits for context, but they are different
resource units and must not be interpreted as a direct runtime comparison.
This is not a hardware benchmark:
quantum state preparation, data loading, repetitions, error correction, and
hardware noise are excluded. For these datasets, classical PCA is the
practical choice; the point is to identify what would have to scale for qPCA
to offer an advantage.
Each run also writes a CSV under `experiments/results/`. `both` compares Iris
and Wine; `all` compares Iris, Wine, and Digits.

## 7. Extension — QPE accuracy versus dimension and eigengap

```bash
python experiments/06_scalability.py
```

This experiment varies the feature dimension of synthetic trace-one spectra
while holding their leading eigenvalues fixed, then varies the gap between the
two largest eigenvalues to test when finite-register QPE can distinguish them.
It also compares the actual spectra of Wine and Digits. Iris is excluded from
this scalability comparison because its four features make it too small and
low-dimensional to be informative. The figure is
saved to `experiments/figures/dataset_comparison/qpca_scalability.png`, and
the report-ready results are saved to
`experiments/results/qpca_scalability.csv`.
The CSV reports system-register and counting-register qubits, phase-grid
spacing, eigenvalue errors, and overlap between the leading pair's conditional
QPE outcome distributions. The simulation computes exact probabilities, not
finite-shot measurements; it does not include state preparation, data loading,
gate counts, or hardware costs. The overlap can fluctuate as the gap changes
because the finite phase grid's alignment affects the outcome distributions.
In the real-data panel, each dataset has a labeled line and the x-axis shows
the counting-register size.

## 8. Classical baseline — randomized SVD

```bash
python experiments/07_randomized_svd.py
```

This compares full covariance PCA, top-\(k\) ARPACK `eigsh`, and randomized
SVD. It runs on Iris, Wine, Digits, and three larger synthetic matrices. It
uses \(k=\min(10,d-1)\), so Iris uses \(k=3\) rather than requesting all four
components. The CSV reports median runtime, top-\(k\) variance captured,
subspace agreement, and the \(\lambda_k-\lambda_{k+1}\) eigengap. Timings use
one BLAS thread and three repetitions; they are local measurements, not
costs comparable to quantum copies or qubits.

The plot is saved to
`experiments/figures/classical_baseline/randomized_svd_comparison.png`, and
the report-ready data is saved to
`experiments/results/randomized_svd_comparison.csv`. These are measurements
of three classical implementations on this machine, not universal runtime
claims. Randomized SVD returns classical component vectors; qPCA's quantum
state output is not identical, so this is not a direct end-to-end qPCA
benchmark.

The same script also runs a randomized-SVD accuracy-versus-cost sweep on
synthetic matrices generated from the controlled spectra used in Experiment 6.
It varies feature dimension, leading eigengap, and the number of power
iterations, and repeats randomized runs with three seeds. The arithmetic
proxy is \(n d \ell(q+1)\), where \(\ell=k+p\) is the sketch size and \(q\)
is the number of power iterations. The plot and CSV are saved as
`experiments/figures/classical_baseline/randomized_svd_accuracy_cost.png` and
`experiments/results/randomized_svd_accuracy_cost.csv`. Small eigengaps can
make the top-vector direction sensitive: in particular, interpret the
Digits top-10 angle together with its measured \(\lambda_{10}-\lambda_{11}\)
gap rather than as an algorithm failure by itself.

## Reproducibility and implementation notes

- All three datasets are loaded locally through `scikit-learn`; no dataset
  download is required.
- The QPE simulator assumes ideal controlled evolution and reports the
  probability distribution of a finite phase register.
- The randomized-SVD baseline uses scikit-learn's randomized range finder;
  its local timings depend on hardware, BLAS, and the selected approximation
  parameters.
- Density-matrix exponentiation consumes one fresh copy of the input density
  matrix per simulated partial-swap step.
- Each dataset's figures are generated under
  `experiments/figures/<dataset>_dataset/`. The combined scalability plot is
  saved under `experiments/figures/dataset_comparison/`.
