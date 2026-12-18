CASJOBS QUERIES
---------------

### Base photometry query, DR19
Context: DR19, JobID: 80370852, 4061607 rows

SELECT ph.objid, ph.ra, ph.dec, ph.petroMag_r, ph.petroMagErr_r, ph.extinction_r, ph.flags, ph.resolveStatus, ph.psfmag_r, ph.modelmag_r, ph.cmodelmag_r, ph.petror50_r
INTO mydb.GALBASE_DR19
FROM GalaxyTag as ph

where ph.petroMag_r - ph.extinction_r < 18.0 and ph.mode = 1

### Base photometry query, DR7
Context: DR7, JobID: 80371046, 3524525 rows

SELECT ph.objid, ph.ra, ph.dec, ph.flags, ph.petroMag_r, ph.petroMagErr_r, ph.extinction_r, ph.psfmag_r, ph.modelmag_r, ph.petror50_r, ph.primTarget into mydb.GALBASE_DR7 from GalaxyTag as ph
  where ph.petroMag_r - ph.extinction_r < 18.0 and ph.mode = 1

### Spectroscopy query, DR19 (for speczs)
Context: DR19, JobID: 80365745, 5112724 rows

SELECT sp.specobjid, sp.ra, sp.dec, sp.legacy_target1, sp.z, sp.zerr into mydb.SpecGalDR19All from SpecObj as sp

### Spectroscopic query, DR19 (for tracers, experimental)
Context: DR19, JobID: 84248862, 5112724 rows

SELECT sp.specobjid, sp.ra, sp.dec, sp.legacy_target1, sp.special_target1, sp.z, sp.zerr, sp.zwarning into mydb.SpecGalDR19D26 from SpecObj as sp

### Spectroscopy query, DR8
Context: DR8, JobID: 80366241, 1653087 rows

SELECT sp.specobjid, sp.ra, sp.dec, sp.legacy_target1, sp.special_target1, sp.z, sp.zerr, sp.zwarning into mydb.SpecGalDR8 from SpecObj as sp

### Detailed photometry query for DR19 (for kcorrect)
Context: DR19, JobID: 80384207, 908760 rows

SELECT ph.objid,
  ph.cmodelmag_u, ph.cmodelmag_g, ph.cmodelmag_r, ph.cmodelmag_i, ph.cmodelmag_z,
  ph.cmodelmagerr_u, ph.cmodelmagerr_g, ph.cmodelmagerr_r, ph.cmodelmagerr_i, ph.cmodelmagerr_z,
  ph.modelmag_u, ph.modelmag_g, ph.modelmag_r, ph.modelmag_i, ph.modelmag_z,
  ph.modelmagerr_u, ph.modelmagerr_g, ph.modelmagerr_r, ph.modelmagerr_i, ph.modelmagerr_z,  
  ph.extinction_u, ph.extinction_g, ph.extinction_r, ph.extinction_i, ph.extinction_z
INTO mydb.SpecMasterCatPhotometry_DR19
FROM GalaxyTag as ph
  JOIN mydb.SpecMasterDR19 as ms on ms.objid = ph.objid


### Detailed photometry query for DR7 (for kcorrect)
Context: DR7, JobID: 81294645, 889212 rows

SELECT ph.objid,
  ph.modelmag_u, ph.modelmag_g, ph.modelmag_r, ph.modelmag_i, ph.modelmag_z,
  ph.modelmagerr_u, ph.modelmagerr_g, ph.modelmagerr_r, ph.modelmagerr_i, ph.modelmagerr_z,
  ph.extinction_u, ph.extinction_g, ph.extinction_r, ph.extinction_i, ph.extinction_z,
  po.fracdev_i, po.devmag_i, po.expmag_i, po.fracdev_r, po.devmag_r, po.expmag_r
INTO mydb.SpecMasterCatPhotometry_DR7
FROM GalaxyTag as ph
  JOIN mydb.SpecMasterDR7 as ms on ms.objid = ph.objid
  JOIN Galaxy as po on po.objid = ph.objid

##### And the separate query for NGC 1275
Context: DR7, JobID: 81295125, 1 row

SELECT ph.objid,
  ph.modelmag_u, ph.modelmag_g, ph.modelmag_r, ph.modelmag_i, ph.modelmag_z,
  ph.modelmagerr_u, ph.modelmagerr_g, ph.modelmagerr_r, ph.modelmagerr_i, ph.modelmagerr_z,
  ph.extinction_u, ph.extinction_g, ph.extinction_r, ph.extinction_i, ph.extinction_z,
  po.fracdev_i, po.devmag_i, po.expmag_i, po.fracdev_r, po.devmag_r, po.expmag_r
INTO mydb.SpecMasterCatPhotometry_DR7_NGC1275
FROM GalaxyTag as ph
  JOIN mydb.SpecMasterDR7_NGC1275 as ms on ms.objid = ph.objid
  JOIN Galaxy as po on po.objid = ph.objid