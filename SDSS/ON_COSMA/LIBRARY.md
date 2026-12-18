Build FLAMINGO library
----------------------

0) If needed (L1_m8), recompute stellar masses in non-standard apertures with `recompute_flamingo_mstar.py`.

1) Pre-extract FLAMINGO simulation data (best on C8): `pre-extract_flamingo_data.py`. It extracts all the relevant simulation data, including recomputed stellar masses if needed (for L1_m8). The output is an HDF5 file `FlamingoExtract...`. Move/copy it to /snap7 for next steps.

2) Compute the observation-compatible features, with `extract_flamingo_data_simplified_c7.py`. This takes long to run (loop over all seeds), so run it via MPI through `slurm_batch_datagen_c7.sh` (or ..._m8_c7.sh for L1_m8). It needs multiple runs for different completeness levels, so set up & submit those in batch via `batch_submit_datagen.sh`. Each rank writes its own output file.

3) When finished, combine the per-rank output files with `combine_flamingo_obs_data.py`, adjusting the `in_root` variable appropriately. Again, this needs to run for multiple completeness levels so easiest to do it via the batch script `batch_combine.sh` (adjust the number of files to the number of MPI ranks used in step 2). Once done, the per-rank files can be deleted (do this!).

4) We now have one large library feature file per completeness. As final step, combine them into one big file with `combine_library_files.py`. This produces a file named something like `FlamingoObsDataMultitier_L2p8m9z_msc0p1_S76_50kpc_inclusive_ML10p2-Msmin10p9_O26.hdf5`, the exact name varying with e.g. snapshot, stellar mass limit, and seed mass limit. This library file is what is then used for the SOPHIA matching to observational data.