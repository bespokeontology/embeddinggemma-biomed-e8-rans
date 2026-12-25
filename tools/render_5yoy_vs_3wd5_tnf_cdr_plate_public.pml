# SPDX-License-Identifier: Apache-2.0
# Deterministic Headless PyMOL Ray-Tracing Script (.pml)
# Target: 300-DPI Side-by-Side Structural Orthogonality & Non-Germline CDR Plate
# Left Panel : PDB 3WD5 (Adalimumab Fab : Human TNF-alpha + PDB 3ALQ TNFR2 Ghost, 2,090 A^3 Overlap)
# Right Panel: PDB 5YOY (Golimumab Fv  : Human TNF-alpha + PDB 3ALQ TNFR2 Ghost, 30 A^3 Distal Graze)
#
# Prerequisites in /tmp (fetched via science-skills or curl from files.rcsb.org):
#   /tmp/5YOY.pdb  (Ono et al. 2018, PMC5980524, 2.73 A)
#   /tmp/3WD5.pdb  (Hu et al. 2013, PMID 23943614, 3.10 A)
#   /tmp/3ALQ.pdb  (Mukai et al. 2010, TNF-TNFR2 complex, 3.00 A)
#
# Headless Overnight Execution:
#   pymol -cq render_5yoy_vs_3wd5_tnf_cdr_plate.pml
#
# Outputs (300 DPI, 16/16 Zero-PII):
#   /tmp/panel_left_3wd5_adalimumab_tnf_300dpi.png   (2400 x 2400 px, 8.0 x 8.0 in @ 300 DPI)
#   /tmp/panel_right_5yoy_golimumab_tnf_300dpi.png   (2400 x 2400 px, 8.0 x 8.0 in @ 300 DPI)
#   /tmp/plate_5yoy_vs_3wd5_side_by_side_300dpi.png  (3600 x 1800 px, 12.0 x 6.0 in @ 300 DPI)

reinitialize

# 1. Deterministic Ray-Tracer, Lighting & Orthoscopic Publication Settings
bg_color white
set orthoscopic, 1
set antialias, 2
set ray_trace_mode, 1
set ray_trace_gain, 0.08
set ray_shadows, 1
set ray_opaque_background, 1
set ambient, 0.28
set direct, 0.55
set specular, 0.25
set shininess, 35.0
set depth_cue, 0
set ray_trace_fog, 0
set cartoon_fancy_helices, 1
set cartoon_smooth_loops, 0
set cartoon_flat_sheets, 1
set cartoon_loop_radius, 0.24
set stick_radius, 0.18
set sphere_scale, 0.34
set surface_quality, 1

# 2. Custom WCAG-Contrast Semantic Palette (Identical Across Both Panels)
set_color tnf_protomer_a,   [0.85, 0.78, 0.66]
set_color tnf_protomer_bc,  [0.86, 0.88, 0.90]
set_color tnf_ef_gh_loop,   [0.82, 0.44, 0.12]
set_color tnfr2_ghost_teal, [0.16, 0.64, 0.56]

set_color adal_vh_slate,    [0.34, 0.42, 0.56]
set_color adal_vl_mist,     [0.64, 0.71, 0.80]
set_color adal_cdr_vermil,  [0.84, 0.19, 0.15]
set_color adal_dq25_acidic, [0.62, 0.06, 0.20]

set_color goli_vh_navy,     [0.14, 0.36, 0.68]
set_color goli_vl_germline, [0.68, 0.82, 0.94]
set_color goli_cdr_gold,    [0.90, 0.62, 0.00]
set_color goli_dq25_basic,  [0.00, 0.54, 0.72]

# 3. Load Primary Crystal Coordinates & Strip Solvent / Crystallization Buffer Ions
load /tmp/5YOY.pdb, raw_5yoy
load /tmp/3WD5.pdb, raw_3wd5
load /tmp/3ALQ.pdb, raw_3alq
remove solvent or inorganic or organic

# 4. Build Canonical TNF-alpha Homotrimer Reference Frame From PDB 5YOY Biological Unit 1 (Chains A, B, C)
create ref_tnf_trimer, raw_5yoy and (chain A+B+C) and polymer.protein
select ref_tnf_a, ref_tnf_trimer and chain A

# Isolate the single Golimumab Fv (VH + VL) bound to TNF-alpha Chain A using sequence-exact pepseq algebra
# (immune to Kabat insertion codes or cloning-tag offsets)
select sel_goli_vh_a, bychain ((raw_5yoy and polymer.protein and pepseq FMSYDGSNKKYADSVKG) within 5.0 of ref_tnf_a)
select sel_goli_vl_a, bychain ((raw_5yoy and polymer.protein and pepseq RASQSVYSYLA) within 8.0 of sel_goli_vh_a)
create right_goli_fv, sel_goli_vh_a or sel_goli_vl_a

# Superpose PDB 3WD5 (Adalimumab Fab + TNF-alpha monomer) onto ref_tnf_a
select sel_3wd5_tnf, bychain (first (raw_3wd5 and polymer.protein and pepseq NALLANGVELRDNQLVVPSE))
super sel_3wd5_tnf, ref_tnf_a
select sel_adal_vh, bychain (raw_3wd5 and polymer.protein and pepseq AITWNSGHIDYADSVEG)
select sel_adal_vl, bychain (raw_3wd5 and polymer.protein and pepseq RASQGIRNYLA)
create left_adal_fab, sel_adal_vh or sel_adal_vl

# Superpose PDB 3ALQ (TNF-alpha : TNFR2 complex) onto ref_tnf_a and extract the SINGLE TNFR2 chain
# (from biological unit 1 chains R/S/T) occupying the orthosteric groove colliding with Adalimumab Fab
select sel_3alq_tnf_one, raw_3alq and polymer.protein and chain A
super sel_3alq_tnf_one, ref_tnf_a
select sel_tnfr2_at_a, bychain (first ((raw_3alq and polymer.protein and chain R+S+T) within 4.0 of left_adal_fab))

# Duplicate identical TNF-alpha homotrimer and TNFR2 ghost envelope for Left (3WD5) and Right (5YOY) complexes
create left_tnf_trimer, ref_tnf_trimer
create right_tnf_trimer, ref_tnf_trimer
create left_tnfr2_ghost, sel_tnfr2_at_a
create right_tnfr2_ghost, sel_tnfr2_at_a

# Delete raw multi-copy asymmetric-unit objects so camera framing and ray-tracing stay clean
delete raw_5yoy
delete raw_3wd5
delete raw_3alq
delete ref_tnf_trimer
delete sel_*
delete ref_tnf_a

# 5. Apply Base Representations & Semantic Domain Coloring
hide everything, all

# Left & Right TNF-alpha homotrimers: Protomer A warm sand + transparent surface; Protomers B/C light neutral grey
show cartoon, left_tnf_trimer or right_tnf_trimer
color tnf_protomer_bc, (left_tnf_trimer or right_tnf_trimer) and (chain B+C)
color tnf_protomer_a,  (left_tnf_trimer or right_tnf_trimer) and chain A
color tnf_ef_gh_loop,  ((left_tnf_trimer or right_tnf_trimer) and chain A) and (pepseq QRETPEGAEA or pepseq LSAEINRPDYLDFAESGQVY)
show surface, (left_tnf_trimer or right_tnf_trimer) and chain A
set transparency, 0.80, (left_tnf_trimer or right_tnf_trimer) and chain A

# Left & Right TNFR2 receptor ghost envelopes (PDB 3ALQ): translucent teal surface showing 2,090 A^3 vs 30 A^3 overlap
show cartoon, left_tnfr2_ghost or right_tnfr2_ghost
show surface, left_tnfr2_ghost or right_tnfr2_ghost
color tnfr2_ghost_teal, left_tnfr2_ghost or right_tnfr2_ghost
set transparency, 0.66, left_tnfr2_ghost or right_tnfr2_ghost

# 6. Style Left Complex — PDB 3WD5 Adalimumab Fab + Makuch et al. (PMC12273444) Non-Germline HLA-DQ Loops
show cartoon, left_adal_fab
color adal_vh_slate, left_adal_fab and bychain (left_adal_fab and pepseq AITWNSGHIDYADSVEG)
color adal_vl_mist,  left_adal_fab and bychain (left_adal_fab and pepseq RASQGIRNYLA)

# Highlight Makuch et al. 2025 experimentally validated immunogenic CDR loops (H41-62/H47-68, H88-109, L18-39)
select adal_imm_loops, left_adal_fab and (pepseq PGKGLEWVSAITWNSGHIDYADSVEGRF or pepseq AEDTAVYYCAKVSYLSTASSLD or pepseq RVTITCRASQGIRNYLAWYQQK)
color adal_cdr_vermil, adal_imm_loops
show sticks, left_adal_fab and (pepseq AITWNSGHIDYADSVEG or pepseq VSYLSTASSLD or pepseq GIRNY or pepseq QRYNRAPYT)

# Highlight non-germline acidic / somatic mutation CA spheres driving strong HLA-DQ2.5 (YADSVEGRF 7.40, GHIDYADSV 7.00) & DQ7.5 cores
select adal_mut_ca, (left_adal_fab and name CA) and (pepseq AIT or pepseq HID or pepseq EGR or pepseq VSYLSTASSL or pepseq GIRN or pepseq RYNRAPY)
color adal_dq25_acidic, adal_mut_ca
show spheres, adal_mut_ca

# 7. Style Right Complex — PDB 5YOY Golimumab Fv + 98.15% Germline VL + Dibasic DQ2.5-Repelling CDRs
show cartoon, right_goli_fv
color goli_vh_navy,     right_goli_fv and bychain (right_goli_fv and pepseq FMSYDGSNKKYADSVKG)
color goli_vl_germline, right_goli_fv and bychain (right_goli_fv and pepseq RASQSVYSYLA)

# Highlight Golimumab non-germline CDR segments (T28I in GFIF, F50/M51/K59 in FMSYDGSNKKY, DRGIAAGGN in CDR-H3, and only S30Y + P96 in VL)
select goli_cdr_loops, right_goli_fv and (pepseq GFIFSSYAMH or pepseq FMSYDGSNKKY or pepseq DRGIAAGGN or pepseq SVYSY or pepseq NWPP)
color goli_cdr_gold, goli_cdr_loops
show sticks, right_goli_fv and (pepseq GFIF or pepseq FMSYDGSNKKY or pepseq DRGIAAGGN or pepseq VYS or pepseq WPP)

# Highlight basic Lys/Arg side-chain & CA anchors (K58-K59 in GSNKKY, R98/R100 in CARDRGI) that electrostatically repel HLA-DQ2.5 P4/P6/P7
select goli_basic_repel, (right_goli_fv and (pepseq NKK or pepseq RDRGI)) and (resn LYS+ARG)
color goli_dq25_basic, goli_basic_repel
show sticks, goli_basic_repel
show spheres, goli_basic_repel and name CA

# 8. Lock Canonical Shared Camera Matrix & Render Individual 2400x2400 (300-DPI) Panels First
orient left_tnf_trimer or left_tnfr2_ghost or right_goli_fv
turn y, 18
turn x, -8

# Panel A (Left Standalone): PDB 3WD5 Adalimumab Fab + TNF-alpha Trimer + TNFR2 Ghost
disable right_tnf_trimer
disable right_tnfr2_ghost
disable right_goli_fv
enable left_tnf_trimer
enable left_tnfr2_ghost
enable left_adal_fab
zoom left_tnf_trimer or left_tnfr2_ghost or left_adal_fab, 5
ray 2400, 2400
png /tmp/panel_left_3wd5_adalimumab_tnf_300dpi.png, dpi=300

# Panel B (Right Standalone, Exact Same Camera Orientation): PDB 5YOY Golimumab Fv + TNF-alpha Trimer + TNFR2 Ghost
disable left_tnf_trimer
disable left_tnfr2_ghost
disable left_adal_fab
enable right_tnf_trimer
enable right_tnfr2_ghost
enable right_goli_fv
ray 2400, 2400
png /tmp/panel_right_5yoy_golimumab_tnf_300dpi.png, dpi=300

# 9. Translate Left (-54 A) and Right (+54 A) Along Screen-Space Camera X-Axis Under Orthoscopic Projection
#    and Render Unified 3600x1800 (12.0 x 6.0 in @ 300-DPI) Side-by-Side Composite Plate
enable left_tnf_trimer
enable left_tnfr2_ghost
enable left_adal_fab
enable right_tnf_trimer
enable right_tnfr2_ghost
enable right_goli_fv

translate [-46.0, 0.0, 0.0], left_tnf_trimer or left_tnfr2_ghost or left_adal_fab, state=0, camera=1
translate [46.0, 0.0, 0.0],  right_tnf_trimer or right_tnfr2_ghost or right_goli_fv, state=0, camera=1

zoom visible, 4
ray 3600, 1800
png /tmp/plate_5yoy_vs_3wd5_side_by_side_300dpi.png, dpi=300

quit
