Pipeline for SDSS galaxy catalogues
-----------------------------------

This document describes the pipeline to produce the SDSS galaxy catalogues.

0) Extract the SDSS data through CasJobs.

1) Compile the photometric catalogues, including spectroscopic redshifts where available. This is done with the script `build_sdss_photo_catalogue.py` (derived from the notebook `SDSS-build-photo-sample.ipynb`), based on the output from CasJobs queries on DR7 and DR19, and produces two tables:
	
	a) `PhotX.fits` [1,883,379 entries], all photometric objects within 1 degree from a spectroscopic tracer galaxy (see below)
	b) `PhotC.fits` [1,735,032 entries], all photometric objects within a reduced radius of 10 arcmin around a spectroscopic tracer. An alternative version, `PhotC5.fits` also exists, which lowers the radius further to 5 arcmin [1,542,297 entries]. Note that this table is *not* used for the main analysis, it is *only* used to calculate the global completeness of the catalogue, as in Fig. 3 and Appendix D2. In particular, it is also *not* used for the local completeness estimation around seeds; that uses the "clean photometric" catalogue `PhotoCX_D26.fits` from step 3 below.

The "spectroscopic tracers" are spectroscopic objects with redshift > 0.01 (to exclude stars), no warnings, and targetted either as LEGACY or PERSEUS. They basically cover the spectroscopic footprint.

Spectroscopic redshifts are pulled from the Wisconsin PCA catalogues, DESI, a DR19 CasJobs query, and SIMBAD.

2) Download and clean the SIMBAD catalogue, with `download_simbad_catalogue.py` and `clean_simbad_catalogue.py`.

3) Reduce the photometric sample to a "clean" version that only includes bona-fide galaxies (many of the entries in PhotX are stars/artefacts). This is done with the (short) script `clean_photx_for_completeness.py`, and produces a smaller table, `PhotoCX_D26.fits` [794,927 entries]. Of these, 614,500 have spec-zs, which is quite a low fraction because the catalogue does not exclude saturated galaxies (though they are flagged through the `SaturFlag` column). Note, the older `PhotoCX.fits` has been verified to be identical to the re-run `PhotoCX_D26.fits` (17 Dec 2026).

4) Compute the kcorrect stellar masses. These are not pre-tabulated but computed by us from the photometry, which we also still need to extract from CasJobs (because doing it for the full photometric catalogues would be too much). There are three parts to it:

	a) Extract ObjID tables, with `extract_kcorrect_objids.py`. This simultaneously writes out the ObjIDs for both DR7 and DR19 (`SpecMasterCatalogue_ObjIDOnly_DR19.dat` and `SpecMasterCatalogue_ObjIDOnly_DR7.dat`).

	b) Upload the two ObjID tables to CasJobs and extract the relevant photometry fields for each object. We need model + cmodel magnitudes, errors, and extinctions for all five bands. If cmodel is not available, we instead need devmag, expmag, and fracdev (for all five bands). Download the resulting tables.

	c) Run `compute_kcorrect_stellar_masses.py`, with the extended photometry extracted in step b) as input, to compute the stellar masses. They are written to `KCorrectTableDR{dr}-B.fits`, aligned with the ObjID tables as input. Note that this step has to be run separately for DR7 and DR19, via a switch at the top of the script.

4) Compile the stellar masses for each object in PhotX, with `compile_sdss_stellar_masses.py`. At the end, it truncates the catalogue to objects in the redshift range 0.001 - 0.11 and with a non-zero mass and writes the output to `SpecGalCatalogueBasic_D26.fits`.

5) Visual inspection of suspicious masses to resolve them. This is done via the Jupyter notebook `SDSS-Galaxies-VisualMstarInspection.ipynb`. It should *not* have to be re-done anymore, only if the underlying catalogue changes significantly. The output is recorded in a series of ASCII tables, within the sub-directory `VisualClassificationsMstar` in the SDSS data directory.

6) Build the final spectroscopic catalogue, with `build_sdss_spectroscopic_catalogue.py`. This ingests the visual mass classification results, assigns a fiducial mass to each object, and then filters out galaxies in the required redshift range and with a mass of at least 8.0. The final catalogue is written to `SpecGalSelect_D26.fits`; this is the main input to the halo mass finding pipeline.