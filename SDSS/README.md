SDSS SOPHIA pipeline
--------------------

Pipeline to go from processed SDSS galaxy catalogue and FLAMINGO library files to the final cluster catalogue.

Last updated: 17 December 2026.

1) Identify seed galaxies and compute their features [`build_seeds_D26.py`]. This takes the spectroscopic galaxy catalogue as input [SpecGalSelect_D26.fits] and writes the basic seed file, for each of the four redshift slices (e.g. 'S0-9p8-Seeds.dat' for slice S0). It also uses the photometric catalogue and prior completeness probability files to estimate the local spectroscopic completeness around each seed. This corresponds to Sections 5.2 (seed finding), 5.3 (features), and 5.4 (local completeness) in the paper.

2) The seed files must be transferred to COSMA, to /cosma7/data/dp004/dc-bahe1/SDSS/.

3) The script to analyse them against the FLAMINGO library is `analyse_seed_features_multifc.py`, called through `slurm_batch_sophia_c7_s0.sh` (for S0, and analogous for the other slices). This writes one output file per MPI rank ['S0-9p8-SeedValues.hdf5.{rank}'], to the main SDSS data directory. 

4) Combine the partial (per-rank) files with `combine_seed_values.py`. This creates one complete seedvalue file [e.g. `S0-9p8-SeedValues.hdf5`]. Once this is done, the temporary per-rank files can be deleted.

5) Transfer the seedvalue files back here for final processing.

6) Identify seeds with high enough halo mass to be of interest, which we call "superseeds" [`find_superseeds.py`]. The halo mass threshold depends on the redshift slice, as listed in Table 1 of the paper. It produces a new table `S0-9p8-SuperSeeds-Initial.dat` (for S0), which includes both the values from the seed file and the results from the matching. 

7) Download images for each superseed from the Legacy Survey data base [`download_superseed_images.py`]. It saves the images in the subdirectory `IMAGES/SeedImages/S{slice}/`, one for each superseed and size (*lots* of files in total). This can take a while.

8) Generate the classification overview images for each superseed [`make_seed_classification_images_D26.py`]. This produces one "dashboard" image with lots of information per superseed, stored in `.../IMAGES/SeedMapsV3/S{slice}/`.

8a) For re-runs, use `find_new_superseeds.py` to identify which superseeds are new or have their central probability changed non-negligibly compared to a previous reference version -- only those need to be visually inspected. The output is a file `S0-9p8-SuperSeeds_Reclassification.dat`

9) Visually classify each superseed with `classify_superseed_images.py`. This creates a widget showing the previously generated overview images, and then records classifications and additional flags. Detailed notes are recorded (manually) in the Excel file `SDSS_Clusters_Dec2026.xlsx`. The classification outcome is saved in `S0-9p8-SuperSeeds_Visual-Classification-O26.dat`.

10) Transcribe the visual classification table into one with one row per seed, with empty rows for non-superseeds [`build_new_vclassfull.py`]. The output is `S0-9p8-Visual-Classification-O26-all.dat`.

10a) For re-runs, new classifications can be merged into an existing classification file with `add_to_vclassfull.py`.

11) Compile a list of superseeds that need re-analysing, because they are (i) too close to the survey edge, (ii) have issues with their stellar mass, or (iii) need to be excluded altogether. These must be written manually into a simple ASCII table, `S0-8p8-ReEvaluate.dat`, with columns `# SeedIndex LimitRad MstarFlag Override Exclude`. LimitRad is the maximum clean radius in Mpc, MstarFlag is 1 if the own stellar mass is unreliable and should be excluded as feature in re-matching, Override is a flag to record whether the new value should be used later, and Exclude flags the seed for exclusion.

12) Transfer the ReEvaluate tables to COSMA, to /cosma7/data/dp004/dc-bahe1/SDSS/.

13) Re-analyse the selected seeds, using the batch script `slurm_batch_sophia_c7_re.sh`, which wraps the script `reanalyse_seed_features_multifc.py`, a slightly adapted version of `analyse_seed_features_multifc.py`. Because there are typically few seeds to reanalyse, it is generally easier to run this on one MPI rank only, in which case there is only one output file `SeedValues_S0-9p8-O26-RE.hdf5.RE.0`.

14) Transfer the re-analysis result file back here.

15) Integrate the re-analysis results into the full superseed table, with `add_reevaluation_results.py`. This produces the final, corrected seedvalue file `S0-9p8-SeedValues_Corrected.hdf5`.

16) Compile the cluster catalogue for each slice, with `compile_cluster_catalogue_D26.py`. This produces a catalogue of objects within a given redshift range, above a given halo mass, and with central flag above a given threshold value, in `S0-9p8-ClusterCatalogue.hdf5`. A slightly reduced version is also stored as ASCII table in `S0-9p8-ClusterCatalogue.dat`.

17) Combine the four slices to one final catalogue, with `combine_sdss_cluster_catalogues.py`. This produces one final CSV table, `CombinedClusterCatalogue_Dec26.csv`.