# References and upstream snapshots

Primary paper: Wenwei Xu, Karthik Balaguru, Andrew August, Nicholas Lalo, Nathan Hodas, Mark DeMaria, and David Judi (2021). *Deep Learning Experiments for Tropical Cyclone Intensity Forecasts*. Weather and Forecasting. DOI: 10.1175/WAF-D-20-0104.1.

The `upstream_*` files are read-only reference snapshots from DOE-ICoM/tropicalcyclone_MLP, commit `73800596fc824c6d3f150fc41af0bdb7b9c3a7dc`, under the accompanying BSD-2-Clause license. They are not executed by this project. The new PyTorch implementation is in `../code/`.

Source audit: the published repository contains historical alternatives and hard-coded local paths. In particular, `load_loyo_data` references a `_w2020` table not listed in the archived dataset, and the checked-in LOYO runner requests reanalysis-only training whereas the paper describes mixed training. Our protocol follows the stated paper experiment and documents deviations instead of executing that runner unchanged.

The frozen feature list is extracted from the literal `hand_features` assignment; no upstream script is imported or executed.
