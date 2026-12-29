# Environment

## Aggregate analyses

The supplementary-table generator and aggregate-evidence tests use Python's standard library. Use a recent Python 3 interpreter (Python 3.10+ syntax is used). The notebook display layer additionally requires IPython/Jupyter.

## Full workflows

`requirements.txt` lists dependencies across the included workflows. Choose a PyTorch installation compatible with the intended CPU/CUDA environment separately; this package does not install a CUDA driver or toolkit. The original environment was managed with Conda.

The saved evaluation notebook metadata recorded Python 3.11.16. Earlier execution logs reported PyTorch 2.11.0+cu128 and an NVIDIA RTX 5090-class GPU. Those observations are not a complete lockfile or a hardware performance specification. Exact versions for every dependency and CPU details were not captured in the published-run manifest; no guessed lockfile is supplied.

The roughly 36.7-minute corrected evaluation time excludes original transformer encoding and sanitizer training. Scikit-learn computations use CPU; the evaluation notebook limits BLAS threading to four. Hardware and library differences will affect timings.
