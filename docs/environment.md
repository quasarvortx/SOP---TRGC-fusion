# Observed audit environment

The environment used for the current static and synthetic verification was
inspected on 2026-12-22 and reported these installed versions:

| Component | Version |
| --- | --- |
| Python | 3.14.2 |
| NumPy | 2.5.3 |
| pandas | 3.0.5 |
| SciPy | 1.18.1 |
| PyTorch | 2.11.0+cu128 |
| torchvision | 0.26.0+cu128 |
| scikit-learn | 1.9.0 |
| Pillow | 12.3.0 |
| tqdm | 4.70.0 |
| pytest | 9.2.0 |

These values describe an existing research/audit environment. They are not a
portable training lock, a complete dependency inventory, or evidence that a
fresh installation was tested. The recovered `p4e1` tests additionally require
a compatible `mimic3benchmark` extractor. During local verification, the
external extractor was authenticated by the two hashes documented in
[`source_provenance.md`](source_provenance.md); it is not redistributed here
because licensing and provenance must be resolved separately.
