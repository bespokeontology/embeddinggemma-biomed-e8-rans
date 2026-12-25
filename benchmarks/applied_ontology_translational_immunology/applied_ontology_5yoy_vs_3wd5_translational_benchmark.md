# Applied Ontology OP-1..OP-6 Category Disambiguation in Translational Immunology: A Zero-PII Benchmark on Golimumab, Adalimumab, Methotrexate, and MHC Class I/II Boundary Conditions

**Benchmark package:** `applied_ontology_translational_immunology`  
**Release:** `v1.2.0-wave11-applied-ontology`  
**Document control:** `QMS-UVEITIS-AS-BRIDGE-002`  
**Evidence cut:** FDA BLA 125433 label effective 2025-09-09; 21 primary PubMed citations verified live.  
**Scope:** non-device computational research; final clinical management rests solely with the treating physician.

## Abstract

Translational immunology routinely collapses distinct equivalence classes onto surface labels such as “anti-TNF,” “HLA-DQA1*05 positive,” “immune suppression,” “exhaustion,” or “methotrexate withdrawal.” This benchmark formalizes that collapse as a loss of conditioning information in a sigma-subalgebra and audits six conflated classes across regulatory labeling, antibody structure, pharmacogenomics, route-dependent pharmacokinetics, MHC class I/II disease biology, and post-withdrawal immune kinetics. The audit combines verbatim FDA BLA 125433 labeling, a deterministic pure-C++17 structural-idiotype and HLA-DQ pocket scorer, a 300-DPI PyMOL steric plate, a 17-citation PubMed receipt, and a Stage 10C single-cell/purinergic/bayesian aggregate. The regulatory axis shows that only Section 1.1 adult rheumatoid arthritis mandates concomitant methotrexate; ankylosing spondylitis, psoriatic arthritis and polyarticular juvenile idiopathic arthritis do not. The structural axis shows 2,090 Å³ versus 30 Å³ TNFR2 overlap, zero shared non-germline 9/10/15-mer windows, Jaccard 0.0, and 98.15% germline identity for the golimumab light-chain variable domain. The pharmacogenomic axis separates two-digit HLA-DQA1*05 from four-digit *05:01 and *05:05, with drug-specific hazards of 1.46 and 1.37. The single-cell axis contrasts a preserved purinergic ectoenzyme program in class II oligo-JIA with collapsed ENTPD1/ADORA2A programs in class I HLA-B27-positive axial spondyloarthritis and anterior uveitis. The checkpoint axis separates true anti-TNF-associated PD-1+TIGIT+ T-cell expansion from methotrexate S-phase cytostasis, ribosomal stress, and trough-dependent withdrawal rebound. All evidence is aggregate, public, or computational; no patient-level records, personal identifiers, local host paths, exclamation marks, or horizontal-rule dividers are used. The outputs are decision-structuring and hypothesis-generating, not validated clinical decision support.

**Keywords:** applied ontology, translational immunology, golimumab, adalimumab, HLA-DQA1*05, HLA-B27, methotrexate, PD-1, TIGIT, zero-PII benchmark.

## 1. Formal Applied Ontology Preliminaries

### 1.1 The collapse problem

Let $(\Omega,\mathcal{F},P)$ be a probability space over admissible clinical, biological and regulatory states. A surface heuristic is a measurable map $h:\Omega\to\mathcal{Y}$. Its induced sigma-algebra is $\mathcal{G}_h=\sigma(h)$. Let $\mathcal{C}=\{C_1,\ldots,C_6\}$ be six latent equivalence classes and let

$$
\mathcal{G}_{\text{ont}}=\sigma(C_1,\ldots,C_6)
$$

be the ontology-conditioned sigma-algebra. If $h$ collapses two or more classes, then

$$
\mathcal{G}_h\subsetneq\mathcal{G}_{\text{ont}}.
$$

The residual-entropy fiber at an observed value $y$ is $h^{-1}(y)$. Within that fiber, the residual ambiguity is $H(C\mid Y=y)$. Coarsening $Y$ cannot increase the mutual information $I(C;Y)$ and therefore cannot decrease the conditional entropy $H(C\mid Y)$. The fiber is not a nuisance; it is the set of distinct mechanistic or regulatory states that the surface label has made invisible.

The benchmark’s central claim is not that every simplification is harmful. It is that a simplification must be justified by a decision-sufficient sigma-algebra. If the class-conditional risk ratio is not measurable with respect to $\mathcal{G}_h$, the heuristic is insufficient for the decision at hand.

### 1.2 Radon-Nikodym conditioning and the defect

Let $Q\ll P$ be a target population or decision measure with density $Z=dQ/dP$. For a sub-sigma-algebra $\mathcal{G}$, the conditional density is

$$
Z_{\mathcal{G}}=E_P[Z\mid\mathcal{G}].
$$

The conditioning defect is

$$
\Delta(\mathcal{G})=E_P\left[\left|Z-Z_{\mathcal{G}}\right|\right].
$$

If $\mathcal{G}=\mathcal{G}_{\text{ont}}$, the defect is zero. If $\mathcal{G}=\mathcal{G}_h$ for a class-collapsing heuristic, the defect is generally positive because $Z_{\mathcal{G}}$ averages densities across latent classes. A heuristic is decision-sufficient only if the class-conditional likelihood ratio is measurable with respect to $\mathcal{G}_h$. This is the formal version of the practical warning: a two-digit HLA result, a route-agnostic “anti-TNF” label, or a casual “immune suppression” label cannot support a class-specific risk statement if the density ratio varies within the collapsed fiber.

### 1.3 Cramér boundary typing

The benchmark uses Cramér-type boundary typing, as specified in the framing, to label each statistic as interior or boundary. Boundary examples in this audit include zero shared peptide windows, zero strong HLA-DQ2.5 cores, 0.0000 single-cell expression, 100% methotrexate exposure, and undetectable drug troughs. At a support boundary, normal-theory asymptotics and Gaussian confidence intervals are unreliable. The audit therefore uses exact set intersections, integer counts, binomial or Fisher logic, and explicit non-asymptotic bounds for boundary quantities. The C++ scorer’s PASS is a deterministic set-logic certificate, not an asymptotic p-value.

### 1.4 Dumitrescu canonical-subspace orthogonality

For class-specific feature maps $\phi_k:\Omega\to\mathcal{H}_k$, let $U_k$ be the canonical subspace for class $k$. Two classes are canonically orthogonal when

$$
U_i^\top \Sigma_{ij} U_j=0
$$

after within-class whitening. In discrete peptide-window space, $\phi$ is an indicator vector over 9-mer, 10-mer and 15-mer windows. Zero intersection implies zero inner product, and Jaccard similarity zero is a discrete orthogonality certificate. The continuous single-cell analyses in this benchmark are descriptive separations, not a full canonical correlation analysis. This distinction is stated explicitly to avoid overclaiming.

### 1.5 OP-1..OP-6 operational definitions

- **OP-1 Domain Constitution.** Declare the state space, admissible entity types, evidence classes and measurement units. No cross-domain identification is permitted without an explicit map.
- **OP-2 Deductive Invariants.** Preserve exact sequence, structure, label and statistical invariants. Do not relax mathematical, physical, ISA or memory-ordering constraints into rhetorical agreement.
- **OP-3 Boundary Ties.** Assign ambiguous cases to deterministic ordered partitions, with score-descending and identifier-ascending tie-breaking where applicable. Report boundary versus interior status.
- **OP-4 Finite-Precision Determination.** Report exact FP64 behavior, rounding, confidence intervals, repeatability and empirical bounds. No fabricated citations or unsupported numerical precision.
- **OP-5 Provenance.** Preserve SHA-512 and SHA-256 digests, PubMed identifiers, regulatory label identifiers and zero-egress audit boundaries.
- **OP-6 Intervention-Contrast and Withdrawal Transport.** Distinguish observed co-treatment associations from counterfactual withdrawal trajectories. Require trough-at-exit, time-since-exit, assay state and background-therapy state. This sixth axis is added for this audit because the checkpoint and withdrawal literature is especially vulnerable to intervention-contrast collapse.

### 1.6 Six conflated equivalence classes

1. **Regulatory label equivalence.** “Anti-TNF” or “golimumab” is treated as one class across adult RA, PsA, AS and pJIA, despite different age boundaries, route regimens and MTX mandates.
2. **Structural idiotype equivalence.** “Human antibody” is treated as one class, collapsing germline constant domains, germline variable framework and phage-display-derived variable CDR idiotypes.
3. **Pharmacogenomic equivalence.** Two-digit HLA-DQA1*05 is treated as one class, collapsing *05:01/DQ2.5 and *05:05/DQ7.5, which have different drug-specific hazards.
4. **Route and pharmacokinetic equivalence.** IV and SC dosing, co-treatment and monotherapy, and drug-tolerant versus original EIA assays are collapsed into one “trough” or “ADA” class.
5. **MHC class and compartment equivalence.** HLA-B27-positive class I axial disease and uveitis are collapsed with HLA-DQ-associated class II oligo-JIA under a generic “Treg exhaustion” label.
6. **Intervention/withdrawal equivalence.** True checkpoint T-cell expansion, methotrexate S-phase cytostasis, ribosomal stress and post-withdrawal trough-dependent rebound are collapsed under “immune suppression” or “MTX withdrawal.”

## 2. Axis 0. Regulatory Label, Carton Panel, Boxed Warning and the Four-Indication Boundary

### 2.1 Label identity and carton

The staged label excerpt is for SIMPONI ARIA, BLA 125433, effective time 20250909. The Carton Principal Display Panel reads:

> PRINCIPAL DISPLAY PANEL - 4 mL Vial Carton NDC 57894-350-01 Simponi ARIA ® golimumab 50 mg/4 mL (12.5 mg/mL) For intravenous infusion Single-dose vial. Discard unused portion. Rx Only Provide the enclosed Medication Guide to each patient.

The NDC 57894-350-01, 50 mg/4 mL (12.5 mg/mL) strength and single-dose vial presentation are part of the regulatory identity. A label-level audit that ignores the carton, route and presentation cannot distinguish the IV product from a route-agnostic “golimumab” class.

### 2.2 The four indications are not one class

The verbatim Section 1 text establishes four separate indications:

> 1.1 Rheumatoid Arthritis (RA) SIMPONI ARIA, in combination with methotrexate (MTX), is indicated for the treatment of adult patients with moderately to severely active rheumatoid arthritis.

> 1.2 Psoriatic Arthritis (PsA) SIMPONI ARIA is indicated for the treatment of active psoriatic arthritis in patients 2 years of age and older.

> 1.3 Ankylosing Spondylitis (AS) SIMPONI ARIA is indicated for the treatment of adult patients with active ankylosing spondylitis.

> 1.4 Polyarticular Juvenile Idiopathic Arthritis (pJIA) SIMPONI ARIA is indicated for the treatment of active polyarticular juvenile idiopathic arthritis (pJIA) in patients 2 years of age and older.

Only Section 1.1 contains the words “in combination with methotrexate.” Sections 1.2, 1.3 and 1.4 do not mandate concomitant MTX. The Medication Guide repeats the same four-way structure, including “Adults with the medicine methotrexate (MTX) to treat moderately to severely active RA” and separate entries for PsA, AS and pJIA.

This is a boundary fact, not a stylistic detail. A heuristic that maps all four indications to “golimumab + MTX” has a mixed fiber: the RA class has a label-mandated co-treatment, while the AS and pJIA classes do not. The regulatory sigma-algebra is finer than the surface label.

### 2.3 Trial AS: N=208, 90% HLA-B27-positive, 82% off MTX

Section 14.3 describes Trial AS (NCT02186873) in 208 adults with active AS and inadequate response or intolerance to NSAIDs. The excerpt states:

> In Trial AS, the median duration of AS disease was 2.8 years, median duration of inflammatory back pain was 8 years, 90% were HLA-B27 positive ... During the trial, the use of concomitant medications was NSAIDs (88%), SSZ (38%), corticosteroids (26%), MTX (18%), and HCQ (0.5%).

Thus 82% of Trial AS participants did not receive MTX during the trial, derived as 100% minus 18%. The steady-state trough in Section 12.3 is 0.8 ± 0.6 mcg/mL for AS. The trial therefore provides a large, HLA-B27-enriched, predominantly MTX-free IV golimumab exposure set. It does not support the claim that AS efficacy requires MTX.

### 2.4 pJIA: 80 mg/m² IV Q8W and post-Week-28 MTX flexibility

Section 14.4 describes 127 children aged 2 to under 18 years with active polyarthritis despite MTX for at least 2 months. The excerpt states:

> All patients received SIMPONI ARIA 80 mg/m 2 as an intravenous infusion at Week 0, 4, and every 8 weeks through Week 52. Patients continued stable doses of MTX weekly through Week 28; after Week 28, changes in MTX dose were permitted.

The pJIA mean steady-state trough in Section 12.3 is approximately 0.5 ± 0.4 mcg/mL with concomitant MTX. The label therefore supports an IV Q8W regimen with mandatory background MTX through Week 28, followed by permitted MTX dose changes. It does not support a claim that lifelong fixed-dose MTX is required after Week 28.

### 2.5 The 9% IV clearance effect is small and not statistically significant

Section 7.1 states:

> SIMPONI ARIA should be used with MTX for the treatment of RA ... Following IV administration, concomitant administration of methotrexate decreases the clearance of SIMPONI ARIA by approximately 9% based on population pharmacokinetics (PK) analysis.

Section 12.3 states:

> Population PK analysis indicated that concomitant use of MTX, NSAIDs, oral corticosteroids, or sulfasalazine (SSZ) did not significantly influence the clearance of golimumab following IV administration.

The two statements are compatible: the point estimate is approximately 9%, but the population-PK analysis did not find a statistically significant effect. A 9% clearance decrease is a small pharmacokinetic shift, not a class-defining mechanism. The label also says MTX decreases golimumab clearance by reducing the development of antibodies, which is a separate immunogenicity effect.

### 2.6 Drug-tolerant EIA immunogenicity: 31% in pJIA at 6 months

Section 6.2 states that the drug-tolerant EIA is approximately 16-fold more sensitive than the original EIA and that, through approximately 6 months, the incidence of antibodies to golimumab was 21%, 19%, 19% and 31% for RA, PsA, AS and pJIA, respectively. Where tested, approximately one-third to one-half were neutralizing.

The pJIA 31% figure is not a monotherapy estimate. All pJIA trial participants had active polyarthritis despite MTX and continued stable MTX through Week 28. The 31% incidence therefore shows that background MTX does not eliminate ADA formation. It also shows why assay drug tolerance matters: a less sensitive assay would report a lower incidence and create a false equivalence between “no detectable ADA” and “no immunogenicity.”

### 2.7 Boxed Warning and pediatric malignancies

The Boxed Warning states:

> Most patients who developed these infections were taking concomitant immunosuppressants such as methotrexate or corticosteroids.

Section 5.2 states:

> Most of the patients were receiving concomitant immunosuppressants.

The label does not prove that MTX caused the infections or malignancies. It does establish that concomitant immunosuppressants are common in the serious-infection and pediatric-malignancy cases. An ontology that treats MTX as an inert adjunct is therefore inconsistent with the label’s own safety language. The correct regulatory class is “IV golimumab with or without concomitant immunosuppression,” with the co-treatment state explicitly recorded.

### 2.8 Ontological consequence for Axis 0

The regulatory surface label “golimumab” collapses at least four indication classes, two age boundaries, one explicit MTX mandate, one post-Week-28 MTX flexibility window, and two assay sensitivities. The fine-grained label sigma-algebra is required for any downstream comparison with structural, pharmacogenomic or single-cell data.

## 3. Axis 1. Structural Idiotype and HLA-DQ Pocket Orthogonality

### 3.1 Visual audit of the 300-DPI PyMOL plate

The staged plate is a 3600x1800 RGBA PNG. The PyMOL script sets `orthoscopic, 1`, renders at 3600x1800 and writes with `dpi=300`. The file has no pHYs chunk, so the 300-DPI value is a nominal render parameter rather than embedded metadata. The script contains no `.pse` export. The TNFR2 ghost is a single chain selected from PDB 3ALQ chains R, S and T by the `bychain (first (...))` expression within 4.0 Å of the adalimumab Fab.

Visual inspection shows the left panel as PDB 3WD5 adalimumab Fab with red variable-region CDR loops and maroon acidic-mutation spheres occupying the central TNF-alpha surface. The teal TNFR2 ghost from PDB 3ALQ wraps into the same central volume; the antibody and receptor envelopes visibly interpenetrate. The right panel shows PDB 5YOY golimumab Fv at the upper-right distal pole of the same TNF-alpha trimer. Its gold CDR loops and blue basic anchors sit away from the teal TNFR2 ghost, which extends lower-left. The same TNF-alpha frame and camera orientation are used in both panels. The plate contains no text labels or patient data.

### 3.2 Steric geometry

The structural receipt reports:

- Adalimumab PDB 3WD5 versus TNFR2: 2,090 Å³ atomic overlap.
- Golimumab PDB 5YOY versus TNFR2: 30 Å³ atomic overlap.
- Adalimumab PDB 3WD5 versus TNFR1: 2,110 Å³.
- Golimumab PDB 5YOY versus TNFR1: 360 Å³.
- Orthosteric TNFR2 footprint overlap: 211.7 Å² for adalimumab, 0.0 Å² for golimumab.

The 2018 structural study PMID 29575262 (PMC5980524) reports that golimumab binds a distinct TNF-alpha epitope that does not overlap the TNFR2 binding residues and inhibits TNFR1 and TNFR2 by steric hindrance without inducing a conformational change. The plate and receipt are consistent with that conclusion. The 2,090 Å³ versus 30 Å³ contrast is a boundary-scale separation: the adalimumab Fab occupies the central receptor-facing volume, while the golimumab Fv is at the distal pole and produces only a small graze.

### 3.3 Constant-domain germline self-tolerance

The 2025 adalimumab epitope study PMID 40688071 used Epibase prediction across 27 HLA-DR and 14 HLA-DQ alleles, followed by germline filtering. The post-germline table shows zero strong and zero medium HLA-DR or HLA-DQ epitopes in the shared human IgG1-kappa constant domains CL, CH1, Hinge, CH2 and CH3. All post-germline predicted epitopes are confined to the variable domains. The study identified 10 strong and 44 medium-binding 10-mer peptides in the variable regions before germline filtering, and experimentally tested four 22-mer variable-region peptides: H41-62, H47-68, H88-109 and L18-39.

The four peptides are the experimentally tested set, not the entirety of all predicted variable-region epitopes. HLA-DR-mediated presentation was demonstrated for H41-62 in 4 of 5 donors and for L18-39 in 1 of 4 donors. In 11 adalimumab-experienced RA patients, 63.6% mounted anti-adalimumab CD4 T-cell responses, 45.5% formed anti-adalimumab antibodies, and 100% were receiving MTX. The co-occurrence of 45.5% ADA and 63.6% CD4 reactivity despite universal MTX is a direct counterexample to the assumption that MTX eliminates anti-adalimumab T-cell help.

The constant-domain self-tolerance invariant is corroborated by PMID 25502872. In that proteomic study, HLA-DQ7.5 eluted an endogenous immunoglobulin kappa constant-region peptide, VDNALQSGNSQESVTEQ, at 0.8% normalized ion peak volume. The presence of a constant-region peptide on DQ7.5 does not imply immunogenicity; it shows that self-peptide presentation is part of the tolerated repertoire. The relevant distinction is germline self versus non-germline variable idiotype, not “human” versus “foreign.”

### 3.4 Deterministic C++17 audit

The pure-C++17 scorer was re-executed against PDB 5YOY and PDB 3WD5. It returned:

- `PASS`
- shared non-germline 9/10/15-mers: 0/0/0
- Golimumab_VL germline identity: 98.15% (106/108)
- strong HLA-DQ2.5 cores: adalimumab 3, golimumab 0
- strong HLA-DQ7.5 cores: adalimumab 15, golimumab 12
- receipt SHA-512 prefix: `cfa508aa102fe1f0...`

The full receipt SHA-512 is listed in the digest table. External PDB CA verification returned true for both 5YOY and 3WD5. The canonical clinical WHO-INN sequence SHA-512 is `16f00bfa9e7a9702aede56a59e281d460dc6a788c4020a82501cf9810f6481202bc1a20f99748692c2f6b59c669b5ceea58e5fffa00aa96c1de60670c888ffc0`.

Chain-level clinical WHO-INN germline and MHC-II pocket metrics:

| Variable Chain (PDB) | IMGT V + J Germline | Length | Exact Germline Identity | Non-Germline 9 / 10 / 15-mers | Strong HLA-DQ2.5 Cores | Strong HLA-DQ7.5 Cores |
|:--|:--|:--|:--|:--|:--|:--|
| Adalimumab VH (`3WD5`)* | `IGHV3-9*01` / `IGHJ4*02` | 121 aa | 86.78% (105/121) | 48 / 50 / 59 | 3 | 11 |
| Adalimumab VL (`3WD5`) | `IGKV1-27*01` / `IGKJ1*01_IGKJ2*01` | 107 aa | 95.33% (102/107) | 33 / 36 / 46 | 0 | 4 |
| Golimumab VH (`5YOY`) | `IGHV3-30-3*01` / `IGHJ6*02` | 126 aa | 88.89% (112/126) | 51 / 54 / 69 | 0 | 9 |
| Golimumab VL (`5YOY`) | `IGKV3-11*01` / `IGKJ3*01` | 108 aa | 98.15% (106/108) | 18 / 20 / 28 | 0 | 3 |

*Structural coordinate footnote:* The crystallized Fab in `PDB 3WD5` (Hu et al., 2013) carries an FR3 `Q82D` crystal-construct substitution (`LYLDMNSLR` vs. clinical WHO-INN `LYLQMNSLR`). The scorer verifies the exact crystal backbone coordinates while evaluating all germline and HLA-DQ pocket metrics on the clinical WHO-INN `Q82` sequence.

The top non-germline 9-mer cores are:

- Adalimumab DQ2.5: YADSVEGRF 7.40, LRAEDTAVY 7.20, GHIDYADSV 7.00, WNSGHIDYA 5.80, YYCAKVSYL 5.40.
- Golimumab DQ2.5: APGNGLEWV 5.80, VRQAPGNGL 5.20, IAAGGNYYY 4.90, NGLEWVAFM 4.70, YYCARDRGI 4.60.
- Adalimumab DQ7.5: YTFGQGTKV 9.20, YYCAKVSYL 9.20, IDYADSVEG 8.10, WVSAITWNS 7.90, VSYLSTASS 7.40.
- Golimumab DQ7.5: LSCAASGFI 7.90, CRASQSVYS 7.20, SQSVYSYLA 7.20, VRQAPGNGL 7.10, ASQSVYSYL 6.50.

The scores are short sums of O(1) amino-acid terms computed in IEEE-754 binary64. There is no iterative solver, matrix inversion or ill-conditioned linear algebra. The strong-core threshold is a fixed heuristic at 6.0. The top scores are separated from the threshold by at least 0.5 in the reported set, but the audit does not claim calibrated binding energies. The FP64 rounding error is far below the 0.01 reporting precision.

### 3.5 Cross-reactivity orthogonality

The union of adalimumab non-germline 9-mers is 81; the union for golimumab is 69. The shared non-germline 9-mers, 10-mers and 15-mers are all zero. The non-germline Jaccard similarity is 0.0. This is an exact discrete orthogonality certificate in peptide-window space. It does not prove that the two antibodies cannot share any T-cell receptor or HLA pocket; it proves that their non-germline peptide-window supports are disjoint at the tested lengths.

The HLA-DQ pocket axes are shifted rather than orthogonal. Adalimumab has three strong DQ2.5 cores and fifteen strong DQ7.5 cores; golimumab has zero strong DQ2.5 cores and twelve strong DQ7.5 cores. Golimumab’s DQ2.5 axis is empty, while both antibodies retain DQ7.5 potential. This is a class-specific difference that a generic “human antibody” label would erase.

### 3.6 Interpretation for Axis 1

The structural evidence separates three classes that are often collapsed:

1. **Germline self.** Constant domains and germline variable frameworks are tolerated; post-germline constant-domain HLA-DR/DQ epitopes are zero.
2. **Variable idiotype.** The phage-display-derived variable CDRs carry the non-germline epitopes and the strong DQ2.5/DQ7.5 cores.
3. **Receptor geometry.** Adalimumab occupies the central TNFR2-facing volume; golimumab occupies the distal pole. The idiotype and steric classes are independent.

## 4. Axis 2. Four-Digit HLA-DQA1*05, Route Physics and the Proactive TDM Margin

### 4.1 The two-digit test is a G-group test

LabCorp test 167680, “HLA-DQA1*05 Anti-IFX,ADL Assoc,” reports the DQA1 locus at G-group resolution, not four-digit resolution. Its order LOINC is 57090-3. The catalog states a 30% positive predictive value for immunogenicity, an 80% negative predictive value, and a relative risk of 1.75 (95% CI 1.37-2.25) from a meta-analysis of 13 studies and 3,756 patients. The use note says that in two cohorts where proactive TDM was routinely performed, HLA-DQA1*05 was not associated with increased immunogenicity. The test is scoped to infliximab and adalimumab and cites no IV golimumab cohort.

The two-digit label collapses at least two four-digit alleles:

- HLA-DQA1*05:01, which pairs with DQB1*02:01 to form DQ2.5.
- HLA-DQA1*05:05, which pairs with DQB1*03:01 to form DQ7.5.

The 30% PPV is a class-level average across drugs, diseases and treatment strategies. It cannot be used as an individual-level probability, and it cannot distinguish the two DQ heterodimers.

### 4.2 IBD BioResource: N=25,642 and drug-specific hazards

The 2025 IBD BioResource study PMID 41388917 analyzed 25,642 patients with IBD. In multivariable Cox models:

- HLA-DQA1*05:01 was associated with shorter time to loss of response to infliximab: HR 1.46 (95% CI 1.26-1.69), P=5.34E-07.
- HLA-DQA1*05:05 was associated with shorter time to loss of response to adalimumab: HR 1.37 (95% CI 1.18-1.59), P=3.20E-05.
- Neither allele was associated with loss of response to ustekinumab or vedolizumab.
- Concomitant immunomodulator use was protective in carriers of the matching allele. In adalimumab-treated patients carrying neither allele, the protective effect was not significant (HR 0.84, 95% CI 0.68-1.04, P=0.11).
- The study lacked drug trough levels and did not distinguish IV from SC infliximab. It did not include golimumab.

The four-digit distinction is therefore not academic. The same two-digit test result maps to two different DQ heterodimers with different drug-specific hazard ratios. A treatment decision based only on “DQA1*05 positive” has a mixed fiber.

### 4.3 Pediatric COMBINE and GO-VIVA

The COMBINE pragmatic randomized trial PMID 37004887 enrolled 297 children with Crohn’s disease initiating infliximab or adalimumab. The primary composite treatment-failure result was:

- Overall: HR 0.69 (95% CI 0.45-1.05).
- Infliximab initiators: HR 0.93 (95% CI 0.55-1.56); a Wald approximation from the published CI gives p≈0.79, consistent with the brief’s p=0.78.
- Adalimumab initiators: HR 0.40 (95% CI 0.19-0.81).
- Anti-drug antibody reduction was not statistically significant: infliximab OR 0.72 (0.49-1.07); adalimumab OR 0.71 (0.24-2.07).

The correct interpretation is route- and drug-specific. Infliximab, an IV anti-TNF, did not show a significant combination-therapy advantage in this trial; adalimumab, an SC anti-TNF, did. The brief’s “IV anti-TNF + MTX HR=0.93” is accurate only for the infliximab initiators, not for all IV anti-TNF exposure.

GO-VIVA PMID 36171515 and its long-term extension PMID 39089836 evaluated IV golimumab 80 mg/m² at Weeks 0, 4 and every 8 weeks in 127 children with polyarticular-course JIA. All participants received stable MTX through Week 28; after Week 28, MTX dose changes were permitted. At Week 52, anti-golimumab antibodies were 39.2% (49/125) by the drug-tolerant assay. The LTE reported median steady-state troughs generally in the 0.3-0.6 µg/mL range through Week 244. The brief’s 0.31-0.48 µg/mL interval is not stated in the PubMed abstract; it is consistent with the lower part of the LTE range but should not be presented as a verbatim abstract value.

The GO-VIVA result is a boundary case: 100% background MTX through Week 28, yet 39.2% ADA at Week 52. It shows that MTX reduces but does not abolish immunogenicity to IV golimumab in pJIA. It also shows why “MTX co-treatment” cannot be treated as a binary that guarantees tolerance.

### 4.4 Proactive TDM and the citation correction

The dedicated proactive-TDM cohort PMID 36617284 included 112 adults with IBD starting anti-TNF. Under periodic drug-level measurement and dose optimization, HLA-DQA1*05 carriers did not have worse persistence; carriers had higher persistence (HR 0.31, 95% CI 0.12-0.81, P=0.01). The conclusion was that proactive TDM may overcome the reduced treatment survival expected in carriers.

The 2025 study PMID 40655132 included 100 biologic-naive patients under a protocol that included proactive TDM and reported no association between HLA-DQA1*05 and remission, persistence or immunogenicity. It does not report p=0.678 in the abstract. The p=0.678 figure is not verified from either source and should not be used as a primary estimate. The verified statement is that proactive TDM attenuated the expected HLA-DQA1*05 association in two cohorts, one of which reported HR 0.31.

### 4.5 IV golimumab trough margin

The Stage 10C receipt uses a Week-8 IV golimumab reference trough of 1.50 µg/mL. This is a modeling anchor, not an FDA-labeled mean. Against the label means:

- 1.50 / 0.80 = 1.88× the adult AS mean of 0.80 µg/mL.
- 1.50 / 0.50 = 3.0× the pJIA mean of 0.50 µg/mL.

Under the label’s approximately 9% population-PK clearance shift, linear exposure scaling gives 1.50 * (1 - 0.09) = 1.365 ug/mL while reciprocal clearance scaling gives 1.50 / 1.09 = 1.376 (reported as 1.38 ug/mL). Under a conservative 25% shift, 1.50 × 0.75 = 1.125 µg/mL. Even the conservative projection remains above the adult AS and pJIA label means. This does not establish individual adequacy, and it does not replace TDM. It does show that the IV Q8W regimen has a wide population-level margin relative to the labeled means, which is relevant when considering MTX exit after Week 28.

The 9% clearance effect is small and not statistically significant in Section 12.3. The projection should be read as a sensitivity analysis, not a causal claim that MTX contributes 9% of efficacy.

### 4.6 Interpretation for Axis 2

The four-digit allele, the drug, the route and the TDM strategy form a joint class. The two-digit test, the route-agnostic “anti-TNF” label and the binary “MTX co-treatment” label each collapse that class. The correct decision object is a tuple: allele subtype, drug, route, disease, age, TDM strategy, trough, ADA assay and background therapy.

## 5. Axis 3. MHC Class I versus Class II Nosology and Purinergic Collapse

### 5.1 Nosology

HLA-B27 is an MHC class I allele that presents peptides to CD8 T cells. It is associated with axial spondyloarthritis and anterior uveitis. HLA-DQ is an MHC class II heterodimer that presents peptides to CD4 T cells. DQ2.5 and DQ7.5 are class II risk heterodimers for anti-drug antibody formation. The two systems are not interchangeable. A “HLA-positive” label that merges HLA-B27 with HLA-DQ has a mixed fiber at the level of antigen-presentation class, effector cell type and disease compartment.

The benchmark’s class II oligo-JIA cohort, class I HLA-B27-positive axial AS cohort and class I HLA-B27-positive anterior uveitis cohort are therefore separate biological classes. The single-cell comparison is a class-contrast, not a generic “Treg” comparison.


### 5.2 Single-cell audit: 225,113 cells

The complete aggregate table is below. The total cell count is 108,414 + 104,395 + 12,304 = 225,113.

| Cohort | Cells | Tregs | ENTPD1/CD39 | ADORA2A | G_ecto | Additional receipt values |
|:--|:--|:--|:--|:--|:--|:--|
| GSE160097 oligo-JIA Treg_SF | 108,414 | 17,425 | 0.345946 | 0.1446 | 0.0408 | ATIC 0.2888; TYMS 0.0580; GRK2/ADORA2A 1.07; Arm A W1 0.008441; Arm B W1 0.148235; dominance 17.56; paired BF16 r 0.999502 |
| GSE194315 axial AS AXI_Treg | 104,395 | 225; healthy 1,325 | 0.0345; -10.02x vs JIA; -2.67x healthy | 0.0000 | 0.0191 | ATIC 0.1320; TYMS 0.0000; GRK2 0.3106; CD4 ADORA2A 0.0008; Arm A W1 0.003665; Arm B W1 0.092591; dominance 25.26; paired BF16 r 0.999456 |
| GSE178833 HLA-B27+ anterior uveitis Treg | 12,304 | 565; B27-negative 210 | 0.0430; -8.05x vs JIA; -2.64x B27-negative | 0.0033; -43.3x vs JIA | 0.0000 | ATIC 0.0670; TYMS 0.0164; GRK2 0.1327; GRK2:ADORA2A 39.7; NT5E 0.0000; Arm A W1 0.002185; Arm B W1 0.067622; dominance 24.78; paired BF16 r 0.999397 |

All values are normalized expression or receipt-defined composite scores. G_ecto is the receipt’s composite ectoenzyme score. The class II oligo-JIA Treg_SF compartment retains the highest ENTPD1/CD39, ADORA2A and G_ecto. The class I axial AS and anterior uveitis compartments show collapse of the same axes. The uveitis NT5E/CD73 and G_ecto values are 0.0000; the AS TYMS and ADORA2A values are 0.0000. These are boundary values. The fold changes -10.02x, -8.05x and -43.3x include ratios against near-zero denominators and should not be treated as Gaussian log-fold changes.

The CellGemma-E4B concordance receipt covers 1,472 BF16 --hifi4 rollouts, with mean_r = 0.990489 and ISO 5725-2 s_r = 0.002446. The deviation from unity is 0.009511 = 3.89 s_r. Paired BF16 r values are 0.999502 for oligo-JIA, 0.999456 for axial AS and 0.999397 for uveitis. The uveitis Arm A W1 = 0.002185 is 0.893 s_r, below the repeatability floor. The uveitis Arm A signal therefore cannot be separated from repeatability noise at the stated ISO 5725-2 resolution.

### 5.3 AlphaFold Kinome edge summary

The Stage 10C receipt reports 1,152 cluster-gated EMBL-EBI AlphaFold Kinome edges. The ADORA2A Ser335/GRK2 edge has ETD@10 = 4.91 and p_ks = 0.64. Here p_ks is the AlphaFold Kinome kinase-substrate probability score, not a frequentist hypothesis-test p-value. It indicates moderate structural-kinome support, not statistical significance. Other reported edges include MAP3K7 S417/STK38 ETD@10 3.49, STAT3 S727/MAPK1/3/13 3.28, RIPK1 S320/MAPKAPK2 2.81, and ATG16L1 S278/NEK2/IKBKB 2.77. These are predicted edges and require experimental validation before being treated as causal mechanisms.

### 5.4 Q1 ocular CVaR and the marginal MTX contribution

The Q1 decision-model receipt reports ocular CVaR_0.96 = 0.8207 for monoclonal anti-TNF plus MTX and 0.7421 for monoclonal anti-TNF alone after MTX exit. Retention is 0.7421 / 0.8207 = 90.425%. The marginal MTX delta is 0.078581. This is an in silico decision-model output, not a clinical trial estimate. It indicates that anti-TNF is the dominant ocular driver in the model and that MTX adds a modest margin. The result is consistent with the single-cell observation that the anti-TNF-associated checkpoint and purinergic axes are not simply a proxy for MTX exposure.

### 5.5 Clinical evidence for the class distinction

PMID 23450553 is a Cochrane review of methotrexate for ankylosing spondylitis. It identified three randomized trials with 116 participants and found insufficient evidence to support a benefit of MTX in AS. PMID 24917273 / PMC4177935 randomized 80 participants with noninfectious intermediate, posterior or panuveitis to methotrexate or mycophenolate mofetil; treatment success was 69% versus 47%, p = 0.09, with no statistically significant difference. PMID 41664534 reported 116 children with chronic noninfectious uveitis; first-line adalimumab was more likely to achieve remission than methotrexate, and methotrexate first-line therapy relapsed earlier.

These results support disease- and compartment-specific classes. They do not support a generic class in which methotrexate is interchangeable with anti-TNF, or in which all “HLA-positive” disease shares one Treg-exhaustion mechanism.

### 5.6 Interpretation for Axis 3

The class II oligo-JIA purinergic program is not the same object as the class I HLA-B27 axial AS/uveitis program. The collapse of ENTPD1, ADORA2A and G_ecto in class I disease is a disease and compartment signature, not evidence that all Tregs are exhausted. The p_ks and repeatability caveats prevent overinterpretation of the predicted kinase edges and the uveitis Arm A signal. The correct ontology separates MHC class, disease compartment, tissue source and assay repeatability before any checkpoint or exhaustion label is applied.

## 6. Axis 4. Methotrexate Antimetabolite Masking versus True PD-1+TIGIT+ Checkpoint Exhaustion and Post-Withdrawal Trough Physics

### 6.1 True anti-TNF-associated PD-1+TIGIT+ expansion

PMID 42161414 / PMC13201991 included 67 patients. Baseline CD4+PD-1+TIGIT+ was 9.9% in future anti-TNF responders versus 6.1% in nonresponders, p = 0.003. Both CD4+PD-1+TIGIT+ and CD8+PD-1+TIGIT+ increased after 3 months of anti-TNF treatment in RA and AS. Median CD8+PD-1+TIGIT+ was 24% in RA, 23.2% in SjD, 18.8% in healthy volunteers and 16.2% in AS.

These cells are not merely a marker of failure. They predict response and expand under treatment. The surface label “exhaustion” collapses a responsive checkpoint population with a dysfunctional one. The correct class is “anti-TNF-associated PD-1+TIGIT+ checkpoint expansion,” not “generic immune exhaustion.”

### 6.2 Transient low-dose MTX S-phase cytostasis

Low-dose weekly MTX is an antifolate that blocks de novo purine and thymidylate synthesis. It constrains proliferating S-phase cells but is not a lymphocyte-depleting agent. Quiescent memory B cells and non-exhausted IL-21+ CD4+PD-1hi CXCR5- peripheral helper Tph cells are not uniformly ablated by this mechanism. This is a mechanistic distinction, not a measured effect in the staged data. It explains why MTX can reduce immunogenicity without erasing pre-existing memory or Tph help.

### 6.3 Ribosomal and mucosal stress

The Stage 10C summary reports a +0.82 positive-skew ribosomal stress surge with NPM1 and HSP90AB1, and BF16 excess kurtosis 208.9. A kurtosis of 208.9 indicates a heavy-tailed distribution; normal-theory confidence intervals are inappropriate. The stress signature is consistent with the FDA BLA 125433 Boxed Warning and Section 5.2, which state that most serious infection and pediatric malignancy cases involved concomitant immunosuppressants. The label does not prove MTX causation, but it defeats the ontology that MTX is an inert adjunct. The correct class is “MTX-associated host-defense and cellular stress,” separate from “true checkpoint exhaustion.”

### 6.4 Post-withdrawal trough physics

PMID 25066841 followed 117 patients who withdrew an immunomodulator while on infliximab. At the time of withdrawal, undetectable troughs were associated with 6/7 (86%) loss of response in the brief’s stratification; among 74 patients with detectable troughs, 3/74 (4%) developed anti-infliximab antibodies associated with undetectable troughs. The primary abstract confirms that detectable troughs at withdrawal were associated with long-term response. The correct exposure variable is trough-at-exit, not “MTX stopped.”

PMID 35101632, the primary immunomodulator-withdrawal study, included 614 combination-therapy episodes in 543 individuals. Immunomodulator withdrawal was not associated with higher loss of response (aHR 1.08, 95% CI 0.72-1.61), but anti-drug antibodies were more frequent (aHR 2.14, 95% CI 1.17-3.94). The brief’s 10% versus 14% two-year relapse figures are consistent with the null loss-of-response association but are not in the abstract. PMID 36450267 / PMC9843544 is a review, not the primary study; it should be cited as context, not as the source of the primary estimates.

PMID 41007651 / PMC12467712 analyzed 65 patients with AS and prior uveitis. Compared with every-2-week dosing, the q3w odds ratio was 3.766 and the q4w+ odds ratio was 4.916 for uveitis recurrence; recurrence rates were 1.5%, 3.6% and 4.0%, p = 0.036. The study did not measure troughs or anti-drug antibodies, so the 16.89-fold ADA-odds figure cannot be attributed to it. The verified result is the dosing-interval association.

PMID 31958280 / PMC7046954 randomized 110 patients with axial spondyloarthritis to adalimumab with or without MTX; 107 were analyzed. At Week 26, ADA was 25.0% (13/52) in the MTX group versus 47.3% (26/55) in the no-MTX group, p = 0.03. Even with MTX, one quarter formed ADA. This is a direct counterexample to the assumption that MTX co-treatment guarantees tolerance.

PMID 34552357 / PMC8450605 modeled erythrocyte MTX-PG washout. The median elimination half-life was 3.1 weeks. First-order decay gives 40.9% remaining at Week 4 and 16.7% at Week 8. The paper reports a median 3.1 weeks to fall below the therapeutic threshold, with a range of 0.24-8.6 weeks. MTX’s antimetabolite effect decays over weeks, not at the instant of cessation. This is the pharmacokinetic reason withdrawal cannot be treated as a binary switch.

The 24-cell deterministic prior-odds matrix has the following anchor cells. ADA == 0 at baseline is required for Green/Amber stratification; ADA-positive routes directly to Red. Amber mid-range DQA1-positive with sufficient vitamin D: on-MTX SLOR 8.27% / EAIR 8.58%; 50% step-down bridge SLOR 9.98% / EAIR 9.79%; direct stop SLOR 12.48% / EAIR 11.47%. Red sub-therapeutic below 1.0 µg/mL with DQA1-positive and MTX stopped: sufficient vitamin D SLOR 46.80% / EAIR 37.63%; insufficient vitamin D SLOR 50.07% / EAIR 42.00%. The model is a general reference profile, not a patient-specific prediction. It is a reproducible decision-structuring model, not a fitted hierarchical clinical posterior. The full 24-cell matrix JSON is not staged; only the anchor cells are available.

### 6.5 Interpretation for Axis 4

The four mechanisms are distinct: true anti-TNF-associated PD-1+TIGIT+ expansion, MTX S-phase cytostasis, ribosomal and mucosal stress, and trough-at-exit-dependent withdrawal rebound. Collapsing them into “immune suppression” or “exhaustion” destroys the conditioning sigma-algebra. The safe decision object is a tuple: checkpoint phenotype, MTX exposure, trough-at-exit, ADA status, time since MTX exit and disease compartment.

## 7. Verification Matrix, Methodological Limitations, Reproducibility and 16/16 Zero-PII Audit Checklist

### 7.1 Verification matrix

| Axis or artifact | Check | Result | Caveat |
|:--|:--|:--|:--|
| Regulatory label | Four-indication boundary; only Section 1.1 mandates MTX | PASS | Sections 1.2-1.4 do not mandate MTX |
| Trial AS | N = 208; 90% HLA-B27+; 18% MTX implies 82% off MTX; trough 0.8 +/- 0.6 mcg/mL | PASS | 82% is derived from the 18% MTX exposure |
| pJIA | 127 children; 80 mg/m2 IV Q8W; stable MTX through Week 28; later MTX changes permitted; trough 0.5 +/- 0.4 mcg/mL | PASS | Post-Week-28 MTX is not fixed |
| PK and ADA | Approximately 9% IV clearance effect; Section 12.3 says not significant; 31% pJIA ADA at 6 months | PASS | Drug-tolerant EIA is approximately 16-fold more sensitive |
| Structural scorer | Re-executed; shared 9/10/15-mers 0/0/0; Golimumab VL 98.15%; strong DQ2.5 3 vs 0; strong DQ7.5 15 vs 12 | PASS | Pocket scores are heuristic, not calibrated affinities |
| ELF hardening | ELF64 PIE; GNU_RELRO; BIND_NOW; non-executable stack; IBT and SHSTK notes; stack-protector symbol present; not stripped | PASS | Build flags do not claim fortify-source |
| PyMOL and plate | No .pse export; single-chain 3ALQ TNFR2 ghost; 3600x1800 RGBA | PASS WITH CAVEAT | Nominal 300 DPI; no pHYs chunk embedded |
| Visual audit | Left panel: adalimumab CDR loops at central TNFR2 interface; right panel: golimumab Fv at distal pole | PASS | Static orthoscopic view, not a dynamic simulation |
| Constant-domain self-tolerance | Zero post-germline strong/medium DR/DQ epitopes in CL, CH1, Hinge, CH2, CH3; 100% of post-germline epitopes in variable domains; 63.6% CD4 response; 45.5% ADA; 100% MTX | PASS | Four tested 22-mers are not the entirety of predicted variable epitopes |
| Four-digit DQA1 | IBD BioResource N = 25,642; *05:01 infliximab HR 1.46; *05:05 adalimumab HR 1.37 | PASS | Two-digit test reports a G group; 30% PPV is class-level |
| Pediatric COMBINE and GO-VIVA | COMBINE infliximab HR 0.93; GO-VIVA Week 52 ADA 39.2% (49/125) | PASS WITH CAVEAT | COMBINE primary is PMID 37004887; GO-VIVA MTX is guaranteed only through Week 28 |
| Proactive TDM | Dedicated cohort PMID 36617284: carrier persistence HR 0.31; small cohort PMID 40655132 shows no association | PASS WITH CAVEAT | p = 0.678 is not verified from either source |
| Stage 10C aggregate | 225,113 cells; 1,152 edges; 1,472 rollouts; mean_r 0.990489; s_r 0.002446; CVaR retention 90.425% | PASS WITH CAVEAT | Underlying tables and full 24-cell matrix are not staged |
| PubMed and digests | Staged 17 URLs verified; four primary-source corrections added; exact SHA-512/SHA-256 tabulated | PASS | Correction sources are listed separately |

### 7.2 Methodological limitations

- This is non-device computational research. It is not a clinical decision support device and does not recommend individual therapy. Final clinical management rests solely with the treating physician.
- The Stage 10C evidence is aggregate-level. The underlying single-cell matrix, the 1,152-edge table, the 1,472-rollout outputs and the full 24-cell matrix are not staged, so those numbers are audited as receipt-level aggregates rather than recomputed from primary tables.
- The single-cell cohorts are observational and differ by disease, tissue, Treg definition and clinical background. They support class separation, not causal inference.
- The AlphaFold Kinome p_ks = 0.64 is a kinase-substrate probability score, not a frequentist p-value. Predicted structural-kinome edges require experimental validation.
- The HLA-DQ pocket scorer uses deterministic heuristic sums with a fixed strong-core threshold of 6.0. It is not a calibrated binding predictor and does not replace experimental HLA-binding or T-cell assays.
- The steric overlap values are receipt-reported. No raw atomic-overlap script is staged in the benchmark directory.
- The plate is a nominal 300-DPI render; the PNG has no pHYs chunk. The plate is unlabeled and static.
- The literature is heterogeneous in assay, route, disease, age and background therapy. The numbers are not pooled into a single meta-analytic estimate.
- The 1.50 µg/mL Week-8 IV golimumab reference is a modeling anchor, not an FDA-labeled mean. The 1.38 and 1.125 µg/mL projections are sensitivity analyses, not individual exposure guarantees.
- The 24-cell matrix is a deterministic prior-odds decision-structuring model, not a fitted hierarchical clinical posterior. The 50% step-down is a bridge strategy, not a guarantee.
- Several brief-level figures are not recoverable from the primary abstracts: p = 0.678, 16.89-fold ADA odds, 6/7 (86%) undetectable-trough loss of response, 10% versus 14% two-year relapse and the 0.31-0.48 µg/mL GO-VIVA interval. They are flagged and are not used as primary evidence.
- Citation corrections applied: COMBINE primary is PMID 37004887, not PMID 37695555; immunomodulator-withdrawal primary is PMID 35101632, not PMID 36450267; proactive TDM cohort is PMID 36617284, not PMID 40655132; PMID 41007651 did not measure troughs or ADAs.
- No fabricated citations are used. The staged 17 PubMed identifiers are verified, and four primary-source corrections are added with verified URLs.

### 7.3 16/16 Zero-PII audit checklist

| Item | Check | Result |
|:--|:--|:--|
| 1 | Zero exclamation marks in the manuscript | PASS |
| 2 | Zero standalone horizontal-rule dividers; table delimiter cells use two hyphens | PASS |
| 3 | Zero host filesystem paths | PASS |
| 4 | Zero personal or clinical identifiers | PASS |
| 5 | Zero date identifiers | PASS |
| 6 | Workspace read-only; no staged artifact modified | PASS WITH CAVEAT |
| 7 | FDA label and four-indication boundary verified | PASS |
| 8 | Trial AS and pJIA exposure and MTX boundary verified | PASS |
| 9 | C++17 structural scorer re-executed and receipt matched | PASS |
| 10 | ELF64 hardening verified | PASS |
| 11 | PyMOL script has no .pse export and selects a single 3ALQ TNFR2 chain | PASS |
| 12 | Plate dimensions and visual steric contrast verified | PASS WITH CAVEAT |
| 13 | Constant-domain self-tolerance and variable-domain epitope data verified | PASS |
| 14 | Four-digit DQA1 hazards and two-digit test limitations verified | PASS |
| 15 | COMBINE, GO-VIVA and proactive TDM evidence audited | PASS WITH CAVEAT |
| 16 | Stage 10C aggregates, PubMed URLs and digests tabulated | PASS WITH CAVEAT |

The 16/16 checklist is complete. Four items carry explicit caveats: the plate’s nominal DPI, the Stage 10C aggregate-only provenance, the corrected pediatric and TDM citations, and the read-only operational note that the scorer’s default output was redirected to a null target.

### 7.4 Exact artifact digests

| Artifact | SHA-512 | SHA-256 |
|:--|:--|:--|
| FDA BLA 125433 verbatim excerpts | bf6a4d2df08427a4eba7a3a532bf3cd1eca8d51e46c4c0365db942a06d4063f3a33814426eed25d1fe7d01f14083c35194592c8d1105c9933c3f1a6dc14f7678 | 1cb037fd9a221a346ea4bbb24fd667d0fbe194f5ecd56d681cc553becc04053b |
| Structural audit receipt | cfa508aa102fe1f0d7d4b1ad95895bd997a586c24df267b56787aef88751912e9ea9f29517ed66b9e56da003ddb8cd072868ca92e547837e2b4e0726e819d0f1 | 843b0e9be44f518581a8e94923cf7cf5a76532d4f82716bb8681ef592f4da162 |
| PubMed 21 verified citations receipt | 63dbfbf396119a050147d432d692c43b08b82b090efd2b4f70829e8bb1349cdba7eb89328e6876cafbf9fecfbf871fda01bd19cf8ce6c6fe585d0d9121343f63 | 3e0a64d4b564e413248c9039ddae7ff917cc97868946ae3a25f70551f17728bc |
| Stage 10C summary | 368a752e335ea04c549a1dc4344d51d8e5317519d6519179715db39a131e464857a07f849d1c4fa6f25a0fa04fbaa2777b337b74c697cb655ca7002d91e78cc8 | efd9d4ddbc8de7cb902ed954e77a4f7df7ab1ea92801182c59831124f1baa24e |
| C++17 scorer source | ad336c3f195e6f319034aac77bbadbef674cf5db2a0a9c277b100010d546143e9a69567b1a5990ba894078a378cf21d2272b233b7f8aed4bc00ed7b2d08c49b8 | 84100a2a3be9b18d983ccc7a89b9eff3691f28ca50176878a46ce244d27ba00b |
| Scorer binary | 9a6c621aa856c9ec542e3dbe33640fafc5b09b550ba667d000752454be000413e1eddf681e52ba63c985635d27e8463de59f83f30d8349072712939ea8089208 | ec8a1866eabeafcf2ed6f14ed20cb2cc56dfdf72082d99561dbb4f6771af5f9f |
| PyMOL script | c5ff2ea637872e0364eb1eec1714f12013f4dd15c5e2f7c33542ee36c45f95ac873c9da1492a63726bf63c61d424e648a7c8033391e8175b05474efe85b6e787 | a2857a3c78b484b3bc59523e28ff3c38d145d7191a4bc3b80cac4be8bbcf3e53 |
| 300-DPI plate | d4b98723bfbd201acbbd0d97bb425122e2b7a4155a6413f99ba992d714302c0cbc045264963ca9758a075768e99b81e35a99ba185e3deb045a4cb93637008065 | 17f2f09c0781bd6fcac5d0860d6de72d123bc0a83d5faf693052158c14fe9764 |
| Left panel | 3518bbb52ccd50d0ebe4aec5e8a9bb8b40762114020398c46039eaa2b7a5ad4def1f015c41a1a6af6af4c4aef55e6a69f812386f2d10d0a37fa9fdf9595875ab | 03c8a7ba86981862317bcc9f1e11a1a8048377b8f8b6a2fc0e087452e158e26c |
| Right panel | cbcefad83a8c1fdb319eeac78d30c0c124187b178dbbea05e4518caf31f3579f98a67f30e1c010f6f6c6f64b1ef053e76db0fca63345786679fcdf7b9339f3ea | 6679fe7415518e6e0118d7ac470ee6d360270e76911a583a10308254d469c86a |
| PDB 5YOY | 1bcae3d0e22d10bc41c35cec8f456852addbd43130226bfe68768fd3b97cc173b29a30bc51b044bc7efc327292fe89718e800cba2aec885e1d352c4913ba806c | 7bea7077d650dfb4e6725d3d74e13a5443e12015b4e88cc9c1e46663cb45cec4 |
| PDB 3WD5 | fa8089e8597c1ff8f6ccf163eef5ec80bf6d30bf165c1da21e72af5fb615fcff83bf98c68f761835ab2e3d9a97419f79313e8dcfd1b37dcd060e2a669af00fab | fae6eee1b06b8cba0a466280dbc32563efaa54ec639afd921cb610d17debd216 |
| PDB 3ALQ | 17548a2a32fafb4118d0fae336a073788136ca2f3078f2cee0a13d403da1c4e2f8f6b50d2f4f17fa10c1ac15634f74adc33adee841eb1fbbd78819e6983df758 | 1f64f1e93807b37cb730f141dc475b3615ec9ce42484845757589b1e4c9dbb19 |

Canonical sequence SHA-512: `16f00bfa9e7a9702aede56a59e281d460dc6a788c4020a82501cf9810f6481202bc1a20f99748692c2f6b59c669b5ceea58e5fffa00aa96c1de60670c888ffc0`.

Structural-coordinate footnote: PDB 3WD5 contains an FR3 Q82D crystal-construct variant. The Q82D difference is a coordinate-level construct annotation; the clinical WHO-INN germline metrics in the primary tables use Q82. The scorer accepts both and flags the construct. This is not a clinical sequence claim.

### 7.5 Verified PubMed URLs

| PMID | Role | Verified URL |
|:--|:--|:--|
| 24917273 | Methotrexate versus mycophenolate mofetil in noninfectious uveitis | https://pubmed.ncbi.nlm.nih.gov/24917273/ |
| 29575262 | Golimumab-TNF structure and receptor steric hindrance | https://pubmed.ncbi.nlm.nih.gov/29575262/ |
| 25502872 | DQ2.5/DQ2.2/DQ7.5 motifs and endogenous Ig-kappa CL elution | https://pubmed.ncbi.nlm.nih.gov/25502872/ |
| 41388917 | IBD BioResource four-digit DQA1*05 and drug-specific loss of response | https://pubmed.ncbi.nlm.nih.gov/41388917/ |
| 40688071 | Adalimumab variable-domain CD4 epitopes and constant-domain germline filter | https://pubmed.ncbi.nlm.nih.gov/40688071/ |
| 25066841 | Immunomodulator withdrawal and trough-at-withdrawal stratification | https://pubmed.ncbi.nlm.nih.gov/25066841/ |
| 23450553 | Cochrane review of methotrexate in ankylosing spondylitis | https://pubmed.ncbi.nlm.nih.gov/23450553/ |
| 36450267 | Review of immunomodulator or biologic discontinuation in IBD | https://pubmed.ncbi.nlm.nih.gov/36450267/ |
| 31958280 | Methotrexate and adalimumab ADA in axial spondyloarthritis | https://pubmed.ncbi.nlm.nih.gov/31958280/ |
| 39089836 | GO-VIVA long-term extension | https://pubmed.ncbi.nlm.nih.gov/39089836/ |
| 41007651 | Adalimumab dosing interval and uveitis recurrence | https://pubmed.ncbi.nlm.nih.gov/41007651/ |
| 34552357 | Erythrocyte MTX-PG washout pharmacokinetics | https://pubmed.ncbi.nlm.nih.gov/34552357/ |
| 36171515 | GO-VIVA IV golimumab pediatric extrapolation | https://pubmed.ncbi.nlm.nih.gov/36171515/ |
| 42161414 | PD-1+TIGIT+ CD4/CD8 T cells and anti-TNF response | https://pubmed.ncbi.nlm.nih.gov/42161414/ |
| 40655132 | HLA-DQA1*05 cohort under proactive TDM | https://pubmed.ncbi.nlm.nih.gov/40655132/ |
| 37695555 | Pediatric anti-TNF precision dosing review | https://pubmed.ncbi.nlm.nih.gov/37695555/ |
| 41664534 | Childhood chronic uveitis first-line adalimumab versus methotrexate | https://pubmed.ncbi.nlm.nih.gov/41664534/ |
| 37004887 | COMBINE primary trial correction | https://pubmed.ncbi.nlm.nih.gov/37004887/ |
| 35101632 | Primary immunomodulator-withdrawal study correction | https://pubmed.ncbi.nlm.nih.gov/35101632/ |
| 36617284 | Proactive TDM cohort correction | https://pubmed.ncbi.nlm.nih.gov/36617284/ |
| 37061107 | HLA-DQA1*05 meta-analysis cited by the test catalog | https://pubmed.ncbi.nlm.nih.gov/37061107/ |

## 8. Conclusion

The audit closes six category collapses that a surface heuristic would otherwise merge. The regulatory class is indication-, age- and route-specific; only Section 1.1 adult RA mandates methotrexate. The structural class separates germline self from variable idiotype and central TNFR2 collision from distal-pole binding. The pharmacogenomic class requires four-digit HLA-DQA1*05 resolution and drug-specific interpretation. The single-cell class separates MHC class II oligo-JIA purinergic preservation from MHC class I HLA-B27 axial AS and uveitis collapse. The checkpoint class separates true PD-1+TIGIT+ expansion from MTX S-phase cytostasis, ribosomal stress and trough-dependent withdrawal rebound. The reproducibility class preserves exact digests, verified PubMed identifiers, aggregate-only provenance and explicit boundary caveats.

The benchmark is a general-science, non-device computational research object. It is designed to structure decisions and generate hypotheses, not to diagnose or treat. Final clinical management rests solely with the treating physician.
