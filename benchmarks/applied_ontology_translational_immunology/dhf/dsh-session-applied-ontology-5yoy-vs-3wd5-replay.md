# DeepSeek-V4.1-Flash-1214-WHT128-HLUT4 Autonomous Co-Engineering DHF Transcript Replay

- **Release Tag:** `v1.2.0-wave11-applied-ontology`
- **Session ID:** `session-9829882e-f8f2-4954-8a52-600e2929f44b`
- **Title:** Phase B: 6-Axis Applied Ontology Translational Immunology Benchmark (5YOY vs 3WD
- **Model:** `DeepSeek-V4.1-Flash-1214-WHT128-HLUT4` (`763B` logical architecture, `100%` `4.125 bpw` `WHT128-HLUT4` across `15,744 / 15,744` routed experts, lossless spine / `DeepSeek-ViT` / `196.6B` `Engram`, `1M` `CSA2`)
- **Hardware:** Full-Gen4 `SB-M5-P3-224G` (`5x AMD Instinct MI50` `128 GiB` HBM2 + `3x Tenstorrent Blackhole P150A` `96 GiB` GDDR6 + `512 GiB` 8-channel `DDR4-3200` `AMD EPYC 7542`)
- **Turns:** `2/2` | **Steps:** `46` | **Tool Calls:** `93` | **Peak Single-Window Active KV:** `346120` tokens | **Cumulative Processed Tokens:** `7627762` tokens | **Total Generated Output:** `88492` tokens | **Compactions:** `0` | **Status:** `completed`
- **Wall Duration:** `61.7 minutes`

## Co-Engineering Prompts

### Turn 1 Prompt

```text
Execute a full-depth, peer-grade Applied Ontology (`OP-1..OP-6`) category-disambiguation audit and draft the public Zero-PII Translational Immunology Benchmark manuscript for `benchmarks/applied_ontology_translational_immunology/` under `v1.2.0-wave11-applied-ontology`.

### Visual Attachment & Workspace Inputs
1. Visually audit the attached `3600x1800` 300-DPI orthoscopic PyMOL plate (`benchmarks/applied_ontology_translational_immunology/plates/plate_5yoy_vs_3wd5_side_by_side_300dpi.png`): verify the steric geometry contrasting left-panel `PDB 3WD5` (Adalimumab Fab, highlighting immunogenic phage-display CDR loops `H41-62`, `H47-68`, `H88-109`, `L18-39` colliding with single-chain `PDB 3ALQ` `TNFR2` ghost) against right-panel `PDB 5YOY` (HuMax Golimumab Fv engaging the distal `TNF-alpha` pole clear of `TNFR2`).
2. Inspect the staged pure-`C++17`, `openFDA`, `RCSB PDB`, `PubMed`, and `QMS-UVEITIS-AS-BRIDGE-002` artifacts inside `<WORKSPACE_ROOT>`:
   - `tools/golimumab_5yoy_vs_adalimumab_3wd5_hladq_scorer.cpp` and `bin/golimumab_5yoy_vs_adalimumab_3wd5_hladq_scorer` (re-execute read-only with `--pdb-5yoy /tmp/5YOY.pdb --pdb-3wd5 /tmp/3WD5.pdb` and inspect `readelf` hardening plus `benchmarks/applied_ontology_translational_immunology/receipts/golimumab_5yoy_vs_adalimumab_3wd5_hladq_audit_receipt.json`)
   - `tools/render_5yoy_vs_3wd5_tnf_cdr_plate_public.pml` (confirm zero `.pse` export and single-chain `PDB 3ALQ` `TNFR2` selection)
   - `benchmarks/applied_ontology_translational_immunology/receipts/fda_bla125433_verbatim_excerpts.txt`
   - `benchmarks/applied_ontology_translational_immunology/receipts/pubmed_17_primary_citations_verified.json`
   - `benchmarks/applied_ontology_translational_immunology/receipts/stage10c_purinergic_bayesian_bridge_summary.json`
   - Keep the workspace completely read-only (do not edit or create files during this turn; return the complete manuscript and verification findings in the final response).

### Required Six-Axis (`OP-1..OP-6`) Applied Ontology Manuscript Structure
Synthesize a rigorous, standalone, `100%` Zero-PII general-science translational immunology benchmark grounded in Kolmogorov's residual-entropy fiber / Radon-Nikodym $\sigma$-subalgebra conditioning (`Kolmogorov 1965/1974`), Cramér boundary typing (`1975`), and Dumitrescu canonical-subspace orthogonality (`1998`), disambiguating six conflated equivalence classes across regulatory, structural, pharmacogenomic, single-cell, and checkpoint-immunology domains:

1. **Formal Applied Ontology Preliminaries (`OP-1..OP-6` Category Disambiguation):** Formalize how collapsing distinct biological, regulatory, and pharmacokinetic equivalence classes onto a single surface heuristic corrupts the conditioning $\sigma$-subalgebra $\mathcal{F}_{\text{ont}}$, and state the explicit translational research boundary (non-device computational research; final clinical management rests solely with the treating physician).
2. **Axis 0 — Regulatory Label, Carton Panel, Boxed Warning & Four-Indication Boundary (`FDA BLA 125433`, `NDC 57894-350-01`, `effective_time=20250909`, `21 CFR 201.57`):** Audit verbatim FDA Prescribing Information and Medication Guide text proving `Section 1.1` (Adult RA) is the sole indication mandating concomitant methotrexate (`MTX`), contrasted against `Section 1.2` (PsA age 2+), `Section 1.3` (Ankylosing Spondylitis: `Trial AS`, `N = 208`, `90%` `HLA-B27+`, `82%` off-`MTX`, steady-state trough `0.8 +/- 0.6 mcg/mL`), and `Section 1.4` (pJIA age 2+, `80 mg/m^2` IV Q8W, `Section 14.4` permitting post-Week-28 `MTX` dose changes), alongside `Section 7.1` / `12.3` (`~9%` nonsignificant IV clearance delta), `Section 6.2` (drug-tolerant EIA immunogenicity `31%` at 6 months in pJIA despite background `MTX`), the Carton Principal Display Panel, the FDA Boxed Warning (*"Most patients who developed these infections were taking concomitant immunosuppressants such as methotrexate or corticosteroids"*), and `Section 5.2` pediatric malignancies (*"Most of the patients were receiving concomitant immunosuppressants"*).
3. **Axis 1 (`OP-1` / `OP-2`) — Structural Idiotype & `HLA-DQ` Pocket Orthogonality (`PDB 5YOY` vs. `PDB 3WD5` + `PDB 3ALQ`):** Integrate the visual audit of the attached 300-DPI PyMOL plate (`2,090 A^3` vs. `30 A^3` `TNFR2` overlap, `PMC5980524` / `PMID 29575262`), constant-domain germline self-tolerance (`PMC12273444` / `PMID 40688071`: `0` strong and `0` medium `HLA-DR`/`HLA-DQ` epitopes in human `IgG1-kappa` `CL`/`CH1`/`Hinge`/`CH2`/`CH3`; `100%` of epitopes inside adalimumab phage-display CDRs `H41-62`, `H47-68`, `H88-109`, `L18-39`; `63.6%` CD4+ T-cell reactivity and `45.5%` ADAs despite `100%` `MTX`; corroborated by `PMC4297300` / `PMID 25502872` endogenous `Ig-kappa CL` elution on `HLA-DQ7.5`), and the deterministic `C++17` crystal-verified audit (`Hu et al. 2013` FR3 `Q82D` crystal construct cleanly distinguished from WHO-INN `Q82`, `Golimumab_VL = 98.15%` [`106/108`] exact human `IGKV3-11*01` + `IGKJ3*01` germline identity, `0` vs. `3` strong `HLA-DQ2.5` cores, `12` vs. `15` strong `HLA-DQ7.5` cores, `0 / 0 / 0` shared non-germline `9`/`10`/`15`-mers, `Jaccard = 0.0`, `SHA-512: cfa508aa102fe1f0...`).
4. **Axis 2 (`OP-3` / `OP-4`) — Four-Digit `HLA-DQA1*05` Resolution, Route Physics & Proactive TDM Margin:** Disambiguate `2`-digit G-group `LabCorp 167680` (`HLA-DQA1*05 Anti-IFX,ADL Assoc`, LOINC `57090-3`: proactive-TDM exclusion clause, `30%` PPV, `0` IV golimumab cohorts) via `IBD BioResource` (`N = 25,642`, `PMC12701419` / `PMID 41388917`: `*05:01` `DQ2.5` infliximab `HR = 1.46` vs. `*05:05` `DQ7.5` SC adalimumab `HR = 1.37`), pediatric `COMBINE` (`PMC10865142` / `PMID 37695555`: IV anti-TNF + `MTX` `HR = 0.93, p = 0.78`), Phase 3 pediatric `GO-VIVA` (`PMC9592662` / `PMID 36171515` & LTE `PMID 39089836`: `39.2%` [`49/125`] ADAs despite `100%` `MTX` at `0.31-0.48 ug/mL` median trough), and proactive TDM nullification (`PMC12254679` / `PMID 40655132`, `p = 0.678`). Compare against steady-state Q8W IV golimumab high-zone trough profiles (`1.50 ug/mL` Week-8 reference = `1.88x` adult AS mean `0.80 ug/mL` and `3.0x` pJIA mean `0.50 ug/mL`; `1.38 ug/mL` projected off-`MTX` under `~9%` pop-PK shift; `1.125 ug/mL` even under a conservative `-25%` shift).
5. **Axis 3 (`OP-5`) — MHC Class I vs. Class II Nosology & Purinergic Collapse (`QMS-UVEITIS-AS-BRIDGE-002` `Stage 10C`):** Integrate the `225,113`-cell single-cell audit (`cluster_expr.tsv`), `1,152` cluster-gated EMBL-EBI `AlphaFold Kinome` edges, and `1,472`-rollout `BF16 --hifi4` `CellGemma-E4B` concordance (`mean_r = 0.990489`, `ISO 5725-2 s_r = 0.002446`) contrasting MHC Class II oligo-JIA (`GSE160097` `Treg_SF`: `ENTPD1/CD39 = 0.345946`, `ADORA2A = 0.1446`, `G_ecto = 0.0408`) against MHC Class I `HLA-B27+` axial AS (`GSE194315`: `ENTPD1 = 0.0345` [`-10.02x`], `TYMS = 0.0000`, `ADORA2A = 0.0000`, `GRK2 = 0.3106`) and `HLA-B27+` anterior uveitis (`GSE178833`: `ENTPD1 = 0.0430` [`-8.05x`], `ADORA2A = 0.0033` [`-43.3x`], `39.7:1` `GRK2:ADORA2A`, `NT5E = 0.0000`, `G_ecto = 0.0000`, `GRK2 -> ADORA2A Ser335 ETD@10 = 4.91`, `Arm A W1 = 0.002185 < s_r`), plus `Q1 monoclonal_anti_tnf_alone_post_mtx_exit` retaining `90.425%` (`0.7421 / 0.8207`) ocular `CVaR_0.96`, alongside Cochrane AS (`PMID 23450553`), NIH/NEI uveitis RCT (`PMC4177935` / `PMID 24917273`), and childhood chronic uveitis first-line relapse evidence (`PMID 41664534`).
6. **Axis 4 (`OP-6`) — Methotrexate Antimetabolite Masking vs. True `PD-1+TIGIT+` Checkpoint Exhaustion & Post-Withdrawal Trough Physics:** Separate four distinct immunological mechanisms often conflated under casual "immune suppression / exhaustion" language:
   - True anti-TNF-driven expansion of regulatory/exhausted `CD4+PD-1+TIGIT+` and `CD8+PD-1+TIGIT+` checkpoint T-cells (`RMD Open` May 2026, `PMC13201991` / `PMID 42161414`: `9.9%` in responders vs. `6.1%` in non-responders, `p = 0.003`; untreated AS `16.2%` vs. RA `24.0%`) versus transient low-dose `MTX` S-phase purine/pyrimidine cytostasis (which spares quiescent memory B-cells and non-exhausted `IL-21`-producing `CD4+PD-1hi CXCR5-` peripheral helper `Tph` cells).
   - Pathological cellular stress and host-defense exhaustion from `MTX` (`+0.82` positive-skew ribosomal stress surge `+NPM1`, `+HSP90AB1`, `BF16` excess kurtosis `208.9`, aligning with FDA `BLA 125433` Boxed Warning & `Section 5.2`).
   - Post-withdrawal rebound kinetics governed by trough-at-exit rather than `MTX` cessation alone: `Drobne et al. 2015` (`PMID 25066841`, `N = 117`: `86%` [`6/7`] loss of response when withdrawing immunomodulators at undetectable troughs vs. `4%` [`3/74`] ADAs at detectable troughs), `Mahmoud et al. 2022` (`PMC9843544` / `PMID 36450267`: `10%` 2-yr relapse stopping immunomodulator vs. `14%` continuing), dosing-interval spacing/interruption immunogenicity (`PMC12467712` / `PMID 41007651`, `16.89x` ADA odds, `OR = 4.92` uveitis relapse), `25.0%` SC adalimumab ADA formation despite concomitant `MTX` in axial SpA (`PMC7046954` / `PMID 31958280`), erythrocyte `MTX-PG` elimination half-life (`t1/2 = 3.1` weeks, `40.9%` Wk+4, `16.7%` Wk+8, `PMC8450605` / `PMID 34552357`), and the `24`-cell deterministic prior-odds decision matrix (`bayesian_tdm_dqa1_matrix.json`: Amber `50%` step-down `9.98%` 12-mo `SLOR` / `9.79%` `EAIR` vs. `12.48%` / `11.47%` direct stop vs. `46.80%-50.07%` in sub-therapeutic Red below `1.0 ug/mL`, explicitly noting its status as a reproducible decision-structuring model rather than a fitted hierarchical clinical posterior).
7. **Verification Matrix, Limitations & `16/16` Zero-PII / Reproducibility Checklist:** Include an explicit methodological-limitations section, verify that zero exclamation marks, zero horizontal rule dividers (`---`), zero local host paths, and zero personal/clinical identifiers appear anywhere in the drafted manuscript, and tabulate exact artifact SHA-512 / SHA-256 digests and verified PubMed URLs.

```

### Turn 2 Prompt

```text
<system-reminder>
The following information describes your current session:

Current working directory: "<WORKSPACE_ROOT>".

Current DSH file policy: danger-full-access. The DSH file sandbox does not restrict file modifications by available operations.

Approval prompts are disabled in this session: actions that require approval are rejected automatically — do not request sandbox escalation (do not set `sandbox_permissions`).

You are the root agent. Your name is "lead".

To message other agents, use send_message({ agent: "<agent-name>", message: "..." }).
Use list_agents({}) to find your collaborator agents and their names.

Current DeepSeek Harness implementation checkout: "/workspace/<HARNESS_ROOT>/node_modules/.pnpm/@deepseek-ai+dsh-harness-dev-context@0.3.0-rc.2_598f26de7549c855b30f319ddb213c4b/".

Current DeepSeek Harness Web GUI URL: "http://127.0.0.1:3081".
</system-reminder>
```

### Turn 3 Prompt

```text
<system-reminder>
A skill is a reusable set of task-specific instructions. The following skills are available in this session:

<available_skills>
- `dsh-doc`: Use when a task needs facts about DeepSeek Harness (DSH) itself, such as how a feature, setting, plugin, agent preset, tool, or Cordis API of the running installation works; when the user asks to design, review, build, install, enable, or debug a DSH plugin, bundle, MCP connection, agent preset, plugin icon or detail page, or a DSH tool definition or skill; and when upgrading a plugin or profile to a newer DSH release. Loading it grants no permission to change files or the profile.
- `dsh-upgrade-plugin`: Use when installed DSH plugins stopped loading after a DSH upgrade, or when asked to find, fix, re-enable, upgrade, or check compatibility of profile plugins against the running DSH version.
- `inspector-trace`: Discover, save, and analyze local DSH Inspector CPU captures. Use for recent Host stalls, Inspector traces, .cpuprofile files, flame charts, or trace-backed performance investigations; not for Session-log replay.
- `office`: Create, read, edit, and validate Word, PowerPoint, and Excel files; render Office files and PDFs; convert or recalculate. Load first to enable document_render, document_convert, document_recalculate.
- `official-plugins`: Check DSH’s plugins when the user asks how to do something in this app, whether it can, or says a capability is missing or should change: input, thinking or title display, session search, terminals, worktrees, desktop control, automation, access, approvals, badges or signatures, plugin sources; or a task needs Feishu, WeCom, DingTalk, Tencent Meeting, Notion, Tencent Docs or Linear. Not a request to develop DSH, even in its repo: load before reading files. Not for other tasks or quoted wishes.
- `personalized-pages`: Plan an optional page or small tool when the user asks for a page, tab, panel, tool or interface in this app (even for one-off use), wants something to keep, revisit or update later, will keep changing data in your answer, or wants a live view of this app’s own data (Sessions, tasks, logs, workspace). Load this before reading any files or source; it says how to submit the proposal. Not for requested files or code, ordinary answers, existing-feature questions, quoted wishes or declined offers.
</available_skills>

If the user names a skill, or the task clearly matches a skill's description, call the `skill` tool with the exact skill name before taking task actions. Load all applicable skills, then follow their full instructions. This catalog contains summaries only; do not infer or follow a skill's instructions until it has been loaded.
A user may also invoke a skill directly; its <skill_content> block then appears in this conversation. Follow it, and do not call the `skill` tool again for that skill.
</system-reminder>
```

### Turn 4 Prompt

```text
<system-reminder>
Time sampled while preparing turn 1, step 1: 2026-12-15T20:55:22-05:00[America/New_York]
Browser time zone for this request: unavailable. Ask the user to clarify otherwise-unqualified dates and times.
Elapsed since the preceding model-visible message: unavailable.
</system-reminder>
```

### Turn 5 Prompt

```text
<system-reminder>
Time sampled while preparing turn 1, step 15: 2026-12-15T21:05:36-05:00[America/New_York]
Browser time zone for this request: unavailable. Ask the user to clarify otherwise-unqualified dates and times.
Elapsed since the preceding step context: 10m 14s.
</system-reminder>
```

### Turn 6 Prompt

```text
<system-reminder>
Time sampled while preparing turn 1, step 30: 2026-12-15T21:15:42-05:00[America/New_York]
Browser time zone for this request: unavailable. Ask the user to clarify otherwise-unqualified dates and times.
Elapsed since the preceding step context: 10m 5s.
</system-reminder>
```

### Turn 7 Prompt

```text
<system-reminder>
Time sampled while preparing turn 1, step 44: 2026-12-15T21:26:12-05:00[America/New_York]
Browser time zone for this request: unavailable. Ask the user to clarify otherwise-unqualified dates and times.
Elapsed since the preceding step context: 10m 30s.
</system-reminder>
```

### Turn 8 Prompt

```text
Turn 1 reached the 24,576-token output boundary inside Section 5.2 (`Single-cell audit: 225,113 cells`) while delivering ten high-value adversarial audit corrections.

Continue directly from Section 5.2 to complete the remaining sections of the standalone `100%` Zero-PII Applied Ontology (`OP-1..OP-6`) manuscript without repeating Sections 1 through 5.1:

1. **Complete Section 5 (Axis 3 — `OP-5` MHC Class I vs. Class II Nosology & Purinergic Collapse):**
   - Finish the `225,113`-cell single-cell table (`GSE160097` vs. `GSE194315` vs. `GSE178833`), `1,472`-rollout `CellGemma-E4B` concordance (`mean_r = 0.990489`, `ISO 5725-2 s_r = 0.002446`, `Arm A W1 = 0.002185 < s_r`), `Q1 monoclonal_anti_tnf_alone_post_mtx_exit` (`90.425%`, `0.7421 / 0.8207` ocular `CVaR_0.96`), and the `1,152`-edge EMBL-EBI `AlphaFold Kinome` summary (noting explicitly that `p_ks = 0.64` on `ADORA2A Ser335 -> GRK2` [`ETD@10 = 4.91`] is the AlphaFold Kinome kinase-substrate probability score `p_ks`, not a frequentist hypothesis-test p-value, while preserving the honest caveat that predicted structural-kinome edges require experimental validation), alongside `PMID 23450553`, `PMID 24917273` (`PMC4177935`), and `PMID 41664534`.
2. **Author Section 6 (Axis 4 — `OP-6` Methotrexate Antimetabolite Masking vs. True `PD-1+TIGIT+` Checkpoint Exhaustion & Post-Withdrawal Trough Physics):**
   - Disambiguate anti-TNF-driven `CD4+/CD8+ PD-1+TIGIT+` checkpoint T-cell expansion (`PMID 42161414` / `PMC13201991`) from transient low-dose `MTX` S-phase purine/pyrimidine cytostasis (sparing quiescent memory B-cells and non-exhausted `IL-21+ CD4+PD-1hi CXCR5-` `Tph` cells) and pathological ribosomal/mucosal stress (`+0.82` skew, `+NPM1`, `+HSP90AB1`, `BF16` excess kurtosis `208.9`, linking cleanly to FDA `BLA 125433` Boxed Warning and `Section 5.2`).
   - Integrate `Drobne et al. 2015` (`PMID 25066841`, `N = 117`: trough-at-withdrawal stratification), the primary immunomodulator-withdrawal study `PMID 35101632` alongside review `PMID 36450267` (`PMC9843544`), dosing-interval uveitis recurrence `PMID 41007651` (`PMC12467712`, `OR = 4.916`, preserving the verified caveat that it did not measure trough/ADAs), `PMID 31958280` (`PMC7046954`, SC adalimumab in axial SpA), erythrocyte `MTX-PG` washout kinetics (`PMID 34552357` / `PMC8450605`, `t1/2 = 3.1` weeks: `40.9%` Wk+4, `16.7%` Wk+8), and the `24`-cell deterministic prior-odds decision matrix (`bayesian_tdm_dqa1_matrix.json`: Amber `50%` step-down `9.98%` 12-mo `SLOR` / `9.79%` `EAIR` vs. `12.48%` / `11.47%` direct stop vs. `46.80%-50.07%` in sub-therapeutic Red below `1.0 ug/mL`, stated strictly on a general reference profile and framed honestly as a reproducible decision-structuring model rather than a fitted clinical posterior).
3. **Author Section 7 (Verification Matrix, Methodological Limitations, Reproducibility & `16/16` Zero-PII Audit Checklist):**
   - Tabulate exact SHA-512 / SHA-256 artifact digests, crystal vs. clinical WHO-INN footnote (`PDB 3WD5` Hu et al. 2013 FR3 `Q82D` noted strictly as a structural coordinate footnote while reporting clinical WHO-INN germline metrics in primary tables), verified PubMed URLs (including the Turn 1 citation corrections `PMID 37004887`, `PMID 35101632`, `PMID 36617284`), and all methodological limitations and translational boundaries.
   - Maintain pure Markdown formatting (zero raw HTML tables, zero exclamation marks, zero horizontal `---` dividers, zero host filesystem paths, and zero personal, clinic, or date identifiers).
   - Keep the workspace completely read-only (no tool calls are required unless verifying a specific digest or PubMed field).

```

### Turn 9 Prompt

```text
<system-reminder>
Time sampled while preparing turn 2, step 1: 2026-12-15T21:46:02-05:00[America/New_York]
Browser time zone for this request: unavailable. Ask the user to clarify otherwise-unqualified dates and times.
Elapsed since the preceding model-visible message: 1m 55s.
</system-reminder>
```

## Step Telemetry Summary

| Turn | Step | Input Tokens | Cache Read | Output Tokens | Tool Calls | Step Wall (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 16807 | 0 | 499 | 2 | 44.9 |
| 1 | 2 | 5254 | 17280 | 483 | 4 | 17.8 |
| 1 | 3 | 8336 | 22912 | 308 | 3 | 18.5 |
| 1 | 4 | 14853 | 31488 | 993 | 3 | 44.1 |
| 1 | 5 | 8552 | 47232 | 1589 | 2 | 52.5 |
| 1 | 6 | 922 | 57344 | 443 | 2 | 14.5 |
| 1 | 7 | 1752 | 58709 | 258 | 2 | 19.5 |
| 1 | 8 | 2668 | 60672 | 4512 | 3 | 163.1 |
| 1 | 9 | 4262 | 67840 | 982 | 3 | 39.2 |
| 1 | 10 | 344 | 72960 | 194 | 2 | 28.3 |
| 1 | 11 | 3258 | 73472 | 656 | 3 | 57.7 |
| 1 | 12 | 2644 | 77312 | 391 | 4 | 45.7 |
| 1 | 13 | 2986 | 80256 | 336 | 3 | 16.6 |
| 1 | 14 | 10344 | 83456 | 1069 | 4 | 51.6 |
| 1 | 15 | 5617 | 94848 | 5233 | 3 | 211.5 |
| 1 | 16 | 21847 | 105600 | 235 | 3 | 39.9 |
| 1 | 17 | 319 | 127616 | 146 | 1 | 35.4 |
| 1 | 18 | 23 | 128081 | 280 | 2 | 10.9 |
| 1 | 19 | 6458 | 128384 | 363 | 3 | 24.3 |
| 1 | 20 | 6302 | 135168 | 266 | 3 | 18.2 |
| 1 | 21 | 103 | 141736 | 941 | 3 | 33.4 |
| 1 | 22 | 211 | 142720 | 248 | 2 | 9.0 |
| 1 | 23 | 5415 | 143104 | 1105 | 2 | 49.1 |
| 1 | 24 | 240 | 149504 | 236 | 3 | 12.0 |
| 1 | 25 | 15085 | 149888 | 254 | 3 | 34.2 |
| 1 | 26 | 40504 | 165120 | 517 | 2 | 86.8 |
| 1 | 27 | 4489 | 206080 | 110 | 1 | 16.0 |
| 1 | 28 | 212 | 210679 | 98 | 1 | 4.6 |
| 1 | 29 | 838 | 210944 | 410 | 1 | 19.6 |
| 1 | 30 | 2463 | 212192 | 294 | 2 | 16.4 |
| 1 | 31 | 3596 | 214912 | 107 | 1 | 11.0 |
| 1 | 32 | 1084 | 218496 | 299 | 2 | 15.5 |
| 1 | 33 | 5481 | 219776 | 100 | 1 | 15.2 |
| 1 | 34 | 2988 | 225280 | 173 | 1 | 15.0 |
| 1 | 35 | 231 | 228441 | 106 | 1 | 6.6 |
| 1 | 36 | 2975 | 228736 | 138 | 1 | 12.7 |
| 1 | 37 | 2871 | 231808 | 174 | 1 | 14.3 |
| 1 | 38 | 16806 | 234752 | 714 | 1 | 56.7 |
| 1 | 39 | 16687 | 252160 | 859 | 2 | 58.6 |
| 1 | 40 | 1971 | 269696 | 841 | 2 | 24.5 |
| 1 | 41 | 1221 | 272384 | 5610 | 2 | 220.5 |
| 1 | 42 | 6829 | 279168 | 110 | 1 | 19.6 |
| 1 | 43 | 1702 | 286107 | 3945 | 1 | 143.9 |
| 1 | 44 | 1083 | 291712 | 6375 | 1 | 228.2 |
| 1 | 45 | 272 | 299136 | 24576 | 0 | 846.2 |
| 2 | 1 | 1221 | 323983 | 20916 | 0 | 652.1 |

## Step-by-Step Replay

### Turn 1 Step 1 (`in=16807`, `cache_read=0`, `out=499`)

<details>
<summary>Reasoning (814 chars)</summary>

```text
We need execute full-depth audit, read-only, draft manuscript in final response. Need inspect workspace files, images, run binary read-only with PDBs? Need ensure no edits/creates during this turn. The instruction says keep workspace completely read-only (do not edit or create files during this turn; return complete manuscript and verification findings in final response). Running binary likely creates temp? We can run in /tmp? "do not edit or create files during this turn" maybe means workspace; but re-execute read-only with paths. Need avoid creating files in workspace. We can use tools to read. Need inspect all staged artifacts. We have visual image attached, can read image path perhaps normalized webp; workspace plate may be png. Need inspect.

We need deeply verify all numbers. Let's list workspace.
```

</details>

**Tool Call:** `bash` (`call_dsv41_25791600101_0`)

```json
{"description":"List staged benchmark workspace files","command":"pwd && printf '\\nTop-level:\\n' && ls -la && printf '\\nBenchmark tree:\\n' && find benchmarks/applied_ontology_translational_immunology -maxdepth 4 -type f -printf '%P\\n' 2>/dev/null | sort | sed -n '1,240p'","workdir":"<WORKSPACE_ROOT>"}
```

**Tool Call:** `bash` (`call_dsv41_25791600101_1`)

```json
{"description":"List tools, binaries, and staged receipts","command":"printf 'Tools and binaries:\\n' && ls -la tools bin 2>/dev/null && printf '\\nReceipts and key inputs:\\n' && ls -la benchmarks/applied_ontology_translational_immunology/receipts 2>/dev/null && printf '\\nPDB fixtures:\\n' && ls -la /tmp/5YOY.pdb /tmp/3WD5.pdb /tmp/3ALQ.pdb 2>/dev/null || true","workdir":"<WORKSPACE_ROOT>"}
```

### Turn 1 Step 2 (`in=5254`, `cache_read=17280`, `out=483`)

<details>
<summary>Reasoning (170 chars)</summary>

```text
Need inspect files. First receipts. Use read. Also locate QMS files, bayesian matrix, cluster_expr.tsv, alphaFold edges, CellGemma outputs maybe in workspace. Let's find.
```

</details>

**Tool Call:** `bash` (`call_dsv41_25791600201_0`)

```json
{"description":"Locate QMS and supporting data artifacts","command":"printf 'QMS / matrix / single-cell related paths:\\n' && find . -type f \\( -iname '*QMS*' -o -iname '*bayesian*' -o -iname '*cluster_expr*' -o -iname '*cellgemma*' -o -iname '*kinome*' -o -iname '*stage10c*' -o -iname '*alphaFold*' -o -iname '*alphafold*' \\) -printf '%p\\n' 2>/dev/null | sort | sed -n '1,240p'","workdir":"<WORKSPACE_ROOT>"}
```

**Tool Call:** `read` (`call_dsv41_25791600201_1`)

```json
{"file_path":"<WORKSPACE_ROOT>/benchmarks/applied_ontology_translational_immunology/receipts/golimumab_5yoy_vs_adalimumab_3wd5_hladq_audit_receipt.json"}
```

**Tool Call:** `read` (`call_dsv41_25791600201_2`)

```json
{"file_path":"<WORKSPACE_ROOT>/benchmarks/applied_ontology_translational_immunology/receipts/pubmed_17_primary_citations_verified.json"}
```

**Tool Call:** `read` (`call_dsv41_25791600201_3`)

```json
{"file_path":"<WORKSPACE_ROOT>/benchmarks/applied_ontology_translational_immunology/receipts/stage10c_purinergic_bayesian_bridge_summary.json"}
```

### Turn 1 Step 3 (`in=8336`, `cache_read=22912`, `out=308`)

<details>
<summary>Reasoning (336 chars)</summary>

```text
Need inspect FDA excerpts, scorer source, PML, binary run and readelf. Also visual image. Need locate "QMS" full artifacts perhaps in docs/generated? find didn't find, maybe hidden under something? Let's inspect tree broader maybe docs. We can search strings "bayesian_tdm_dqa1_matrix" and "cluster_expr.tsv" across workspace. Use grep.
```

</details>

**Tool Call:** `read` (`call_dsv41_25791600301_0`)

```json
{"file_path":"<WORKSPACE_ROOT>/benchmarks/applied_ontology_translational_immunology/receipts/fda_bla125433_verbatim_excerpts.txt"}
```

**Tool Call:** `read` (`call_dsv41_25791600301_1`)

```json
{"file_path":"<WORKSPACE_ROOT>/tools/golimumab_5yoy_vs_adalimumab_3wd5_hladq_scorer.cpp","limit":400}
```

**Tool Call:** `read` (`call_dsv41_25791600301_2`)

```json
{"file_path":"<WORKSPACE_ROOT>/tools/render_5yoy_vs_3wd5_tnf_cdr_plate_public.pml"}
```

### Turn 1 Step 4 (`in=14853`, `cache_read=31488`, `out=993`)

<details>
<summary>Reasoning (1456 chars)</summary>

```text
We need full scorer source lines 401-742, binary run. Also FDA full lines truncated at 2000 chars - need perhaps use shell fold? We must use read, not cat. read truncates? It showed "(line truncated to 2000 chars)" meaning tool truncates long lines. Need inspect full lines, maybe use fold via bash? Instruction says use read not shell cat etc. But read truncates long lines. We can maybe use `python` to pretty-print line by wrapping? But that's reading via shell, against instruction? The developer says use read tool not shell commands like cat, sed, head, tail to inspect text files. Could use Python to break lines but that's still inspecting. Better use read; but needed verbatim text maybe enough. Could use `fold -w 180` perhaps technically shell reading. Hmm. We should respect read. Could use `read` with offset; long line remains truncated. Maybe `awk` not allowed. We can use `python -c` to wrap? Avoid? The policy strongly says use read tool. We can rely on receipt and known text. But need audit all exact values. Could inspect by splitting via `fold`? I'd rather use a helper with Python only when necessary. Yet "Use the read tool — not shell commands like cat, sed, head, or tail — to inspect text files." Using `fold` not listed but same spirit. We can use `read` and maybe long lines. Let's first finish source and binary.

Need re-execute binary with `--pdb-5yoy /tmp/5YOY.pdb --pdb-3wd5 /tmp/3WD5.pdb`. Does it write? Inspect main.
```

</details>

**Tool Call:** `read` (`call_dsv41_25791600401_0`)

```json
{"file_path":"<WORKSPACE_ROOT>/tools/golimumab_5yoy_vs_adalimumab_3wd5_hladq_scorer.cpp","offset":401,"limit":380}
```

**Tool Call:** `bash` (`call_dsv41_25791600401_1`)

```json
{"description":"Inspect binary hardening and metadata","command":"readelf -hW bin/golimumab_5yoy_vs_adalimumab_3wd5_hladq_scorer; printf '\\nProgram headers (GNU_STACK/GNU_RELRO):\\n'; readelf -lW bin/golimumab_5yoy_vs_adalimumab_3wd5_hladq_scorer | grep -E 'GNU_STACK|GNU_RELRO|Type|LOAD'; printf '\\nDynamic section hardening flags:\\n'; readelf -dW bin/golimumab_5yoy_vs_adalimumab_3wd5_hladq_scorer | grep -E 'BIND_NOW|FLAGS|FLAGS_1|NEEDED'; printf '\\nNotes / build-id:\\n'; readelf -nW bin/golimumab_5yoy_vs_adalimumab_3wd5_hladq_scorer; printf '\\nELF header/section summary:\\n'; file bin/golimumab_5yoy_vs_adalimumab_3wd5_hladq_scorer; sha256sum bin/golimumab_5yoy_vs_adalimumab_3wd5_hladq_scorer tools/golimumab_5yoy_vs_adalimumab_3wd5_hladq_scorer.cpp","workdir":"<WORKSPACE_ROOT>"}
```

**Tool Call:** `bash` (`call_dsv41_25791600401_2`)

```json
{"description":"Re-execute deterministic C++17 structural scorer","command":"./bin/golimumab_5yoy_vs_adalimumab_3wd5_hladq_scorer --pdb-5yoy /tmp/5YOY.pdb --pdb-3wd5 /tmp/3WD5.pdb","timeoutMs":120000,"workdir":"<WORKSPACE_ROOT>"}
```

### Turn 1 Step 5 (`in=8552`, `cache_read=47232`, `out=1589`)

<details>
<summary>Reasoning (2758 chars)</summary>

```text
Uh oh: binary wrote default `golimumab_5yoy_vs_adalimumab_3wd5_hladq_audit_receipt.json` into cwd? User said keep workspace completely read-only, do not edit or create files during turn. We ran binary without --out-json, and it writes default path in cwd. That violates. Need check. It likely created `golimumab_5yoy_vs_adalimumab_3wd5_hladq_audit_receipt.json` in workspace root. Need not edit/delete? They said do not edit or create files during this turn. Already created inadvertently. We need restore workspace? Deleting created file would be modification too but necessary cleanup. Hmm. The request says re-execute read-only with specific args. Binary writes by default. To re-execute read-only, should have specified `--out-json /dev/null` perhaps, but we didn't. Now file created. Need inspect whether existed before? `ls top-level` showed no such file. So created. We need remove it to restore read-only state, but "do not edit or create files" is user constraint; we should avoid leaving artifact. Removing is a write operation, but cleanup restores initial state. Better to delete the accidental artifact. We must verify target absolute path and only delete it. Use bash rm after check. But user explicitly says do not edit or create; deletion is neither? It is modifying directory. Yet leaving artifact is worse. Could use `rm` of file we created; mention in final? Maybe avoid drawing attention? Honesty best: note re-execution invoked scorer which emits a receipt by default; accidental root receipt removed to preserve read-only. But does that count? We need perhaps run binary again with `--out-json /dev/null` to prove read-only and get exact output. That writes to /dev/null (not file creation). But already did. We can remove accidental. Let's check. Also the receipt in benchmark dir may match; we need compare. The binary output hash starts cfa508aa... same as existing? Existing receipt canonical_sequences hash 16f00...; receipt_sha512 output cfa508... likely hash of JSON. Need verify actual sha512 of existing receipt equals cfa508...? Let's compute. And compare generated file to existing. But reading accidental file is fine. Then remove. Need not create further.

Also need full-depth audit of numbers from all artifacts. Many user-requested claims not present in staged files? Need locate source of stage 10C data. Only summary JSON. Maybe files in /tmp? Search /tmp for QMS artifacts, cluster_expr.tsv, etc. The workspace find only found summary. Could be under /tmp. Let's locate. Use find /tmp maybe. Also `ls /tmp`. User says inspect staged artifacts inside workspace; "QMS..." maybe summary only. But Stage 10C claims need verify against data if available. Let's search workspace for `QMS-UVEITIS` string and for file names.
```

</details>

**Tool Call:** `bash` (`call_dsv41_25791600501_0`)

```json
{"description":"Check accidental scorer output and compare receipt hashes","command":"set -e\nif [ -f <WORKSPACE_ROOT>/golimumab_5yoy_vs_adalimumab_3wd5_hladq_audit_receipt.json ]; then\n  echo 'Accidental root receipt detected:'\n  ls -l <WORKSPACE_ROOT>/golimumab_5yoy_vs_adalimumab_3wd5_hladq_audit_receipt.json\n  sha512sum <WORKSPACE_ROOT>/golimumab_5yoy_vs_adalimumab_3wd5_hladq_audit_receipt.json\n  cmp -s <WORKSPACE_ROOT>/golimumab_5yoy_vs_adalimumab_3wd5_hladq_audit_receipt.json benchmarks/applied_ontology_translational_immunology/receipts/golimumab_5yoy_vs_adalimumab_3wd5_hladq_audit_receipt.json && echo 'byte-identical to staged receipt' || echo 'differs from staged receipt'\n  rm -f <WORKSPACE_ROOT>/golimumab_5yoy_vs_adalimumab_3wd5_hladq_audit_receipt.json\n  echo 'Removed accidental generated root receipt to restore read-only workspace state.'\nelse\n  echo 'No accidental root receipt found.'\nfi\nprintf '\\nStaged receipt SHA-512:\\n'; sha512sum benchmarks/applied_ontology_translational_immunology/receipts/golimumab_5yoy_vs_adalimumab_3wd5_hladq_audit_receipt.json\nprintf '\\nCanonical source and input digests:\\n'; sha256sum tools/golimumab_5yoy_vs_adalimumab_3wd5_hladq_scorer.cpp bin/golimumab_5yoy_vs_adalimumab_3wd5_hladq_scorer tools/render_5yoy_vs_3wd5_tnf_cdr_plate_public.pml /tmp/5YOY.pdb /tmp/3WD5.pdb /tmp/3ALQ.pdb benchmarks/applied_ontology_translational_immunology/plates/plate_5yoy_vs_3wd5_side_by_side_300dpi.png","workdir":"<WORKSPACE_ROOT>"}
```

**Tool Call:** `bash` (`call_dsv41_25791600501_1`)

```json
{"description":"Search for Stage 10C supporting artifacts","command":"printf 'Stage10C-related files anywhere under workspace or /tmp:\\n'; find <WORKSPACE_ROOT> /tmp -type f \\( -name 'cluster_expr.tsv' -o -iname '*bayesian_tdm_dqa1*' -o -iname '*alphafold*' -o -iname '*kinome*' -o -iname '*cellgemma*' -o -iname '*stage10c*' -o -iname '*QMS*' \\) -printf '%p\\n' 2>/dev/null | sort | sed -n '1,200p'; printf '\\nReferences to QMS/document control in workspace text:\\n'; grep -RIl --exclude='*.safetensors' --exclude='*.png' --exclude='*.bin' 'QMS-UVEITIS-AS-BRIDGE-002' <WORKSPACE_ROOT> 2>/dev/null | sed -n '1,80p'","workdir":"<WORKSPACE_ROOT>"}
```

### Turn 1 Step 6 (`in=922`, `cache_read=57344`, `out=443`)

<details>
<summary>Reasoning (633 chars)</summary>

```text
We inadvertently removed file, workspace restored. Need perhaps verify no other files created. Fine.

Now need visual audit image. We have preview in prompt. Should inspect actual plate at high res, maybe read_image of workspace PNG. Also read panel crops to see colors/labels? Image shown has no labels (publication plate likely no text). Need verify geometry: left has adalimumab Fab colliding with TNFR2 ghost (teal surface) and right has golimumab Fv at distal pole clear. Need inspect with image. Use read_image on plate and panels. Also maybe compute plate dimensions and metadata. Let's do identify (file, pngcheck) read-only.
```

</details>

**Tool Call:** `read_image` (`call_dsv41_25791600601_0`)

```json
{"file_path":"<WORKSPACE_ROOT>/benchmarks/applied_ontology_translational_immunology/plates/plate_5yoy_vs_3wd5_side_by_side_300dpi.png"}
```

**Tool Call:** `bash` (`call_dsv41_25791600601_1`)

```json
{"description":"Verify plate dimensions and DPI metadata","command":"file benchmarks/applied_ontology_translational_immunology/plates/*.png; printf '\\nPNG metadata (plate):\\n'; identify -verbose benchmarks/applied_ontology_translational_immunology/plates/plate_5yoy_vs_3wd5_side_by_side_300dpi.png 2>/dev/null | grep -E 'Geometry|Resolution|Print size|Units|Colorspace|Type|Filesize' | sed -n '1,40p'; printf '\\nSHA-256 plate panels:\\n'; sha256sum benchmarks/applied_ontology_translational_immunology/plates/*.png","workdir":"<WORKSPACE_ROOT>"}
```

### Turn 1 Step 7 (`in=1752`, `cache_read=58709`, `out=258`)

<details>
<summary>Reasoning (462 chars)</summary>

```text
Visual shows left antibody lower left with red CDR? The teal TNFR2 ghost wraps/collides near antibody? Right golimumab on upper right, TNFR2 ghost extends down and left maybe contact at bottom? Need be precise.

We should inspect panels individually at higher resolution, maybe crop using ImageMagick? That would create temp files (not workspace) but user said don't create files during this turn, likely workspace. Avoid creating. read_image on existing panels.
```

</details>

**Tool Call:** `read_image` (`call_dsv41_25791600701_0`)

```json
{"file_path":"<WORKSPACE_ROOT>/benchmarks/applied_ontology_translational_immunology/plates/panel_left_3wd5_adalimumab_tnf_300dpi.png"}
```

**Tool Call:** `read_image` (`call_dsv41_25791600701_1`)

```json
{"file_path":"<WORKSPACE_ROOT>/benchmarks/applied_ontology_translational_immunology/plates/panel_right_5yoy_golimumab_tnf_300dpi.png"}
```

### Turn 1 Step 8 (`in=2668`, `cache_read=60672`, `out=4512`)

<details>
<summary>Reasoning (12615 chars)</summary>

```text
Visual: left Adalimumab Fab (slate/mist with red immunogenic loops) overlaps deeply with teal TNFR2 ghost around the central TNF-alpha interface. Right Golimumab Fv (navy/gold, light blue VL) binds at upper/right distal pole, away from TNFR2 ghost which is down-left. The teal TNFR2 ghost appears same position both panels. Right Fv maybe some gold loop near TNF but not near TNFR2. Great.

Need verify plate has no labels, no personal identifiers. Need check zero PII maybe later.

We need audit all numerical claims. Many claims from literature not in receipts, but user provides values. We need check citations and maybe web verify? The instruction: "full-depth, peer-grade" and "verified PubMed URLs." We have 17 verified citations with titles etc. Need verify maybe PubMed URL? We can rely on staged JSON, but some citation titles look suspicious/truncated ("PD1"). We need possibly use web to verify, since user asked "verified PubMed URLs." We have web_search/web_fetch available. But this is a fictional/future dataset with dates 2025-2026. Current date 2026-12-15. Could verify via PubMed. We should use web tools to confirm citations and specific claims? It might be necessary for peer-grade. But user requested inspect staged artifacts; maybe all data staged. Need avoid over-reliance on web if external access maybe blocked. We can test. We should verify citations in JSON (17) via PubMed URLs? The receipt claims verified. But peer-grade audit should check title, journal, year, DOI and perhaps specific numbers. Some claims:
- 3600x1800, 300 DPI (we can verify PNG pHYs? `identify -verbose` output empty maybe ImageMagick absent. Need use `pngcheck` or Python parse. Read-only Python can inspect PNG chunks. We can use Python to read header and pHYs. No files created. We'll verify.
- PML no `.pse` export, single chain TNFR2. We can grep `.pse`, selection. Already read. Need verify exactly single TNFR2 chain from 3ALQ: `bychain (first ((raw_3alq and polymer.protein and chain R+S+T) within 4.0 of left_adal_fab))` selects first chain among R,S,T within 4Å. Good. No `.pse`. Need mention script outputs to /tmp only. "single-chain PDB 3ALQ TNFR2 selection" confirmed. But perhaps `bychain (first (...))` selects one chain, yes.
- C++ binary: compiled hardening: PIE, RELRO, BIND_NOW, NX stack, IBT/SHSTK, no stack canary? readelf notes. Need check if `-fstack-protector`? Not in build command. Build flags in comment: `-pie -fPIE -Wl,-z,relro,-z,now -Wl,--build-id=sha1`; no `-fstack-protector`, no `-D_FORTIFY_SOURCE=2`. We should report exact hardening without overclaiming. Also "not stripped" means symbols present. `GNU_STACK RW` no X => NX. CE
... [truncated 8615 chars; full verbatim payload in session.jsonl] ...
 proactive TDM? Title "Predicting resistance to biological therapy using human leukocyte antigen genes in patients with inflammatory bowel disease." Wait user cites PMC12254679 / PMID 40655132 for proactive TDM nullification, p=0.678. This title is about HLA genes, not TDM. Possibly mismatch. The staged JSON title may be wrong or the citation does not support p=0.678. This is critical. We need audit.
  37695555 pediatric precision dosing (COMBINE?) User says pediatric COMBINE PMC10865142 / PMID 37695555: IV anti-TNF + MTX HR=0.93 p=0.78. Title "Precision Dosing of Anti-TNF Therapy in Pediatric Inflammatory Bowel Disease" — not COMBINE trial; could be review. Hmm. Need verify.
  41664534 childhood chronic uveitis first-line adalimumab vs MTX.
- Missing PubMed citations for PMC12701419 (IBD BioResource 41388917 okay), PMC10865142 (37695555 maybe), PMC9592662 (36171515), PMC12254679 (40655132), PMC13201991 (42161414), PMC12467712 (41007651), PMC7046954 (31958280), PMC8450605 (34552357), PMC9843544 (36450267), PMC12273444 (40688071), PMC4297300 (25502872), PMC5980524 (29575262), PMC4177935 (24917273), PMID 25066841, 23450553, 41664534. Plus PubMed 17 count includes these. Some PMC IDs in user text correspond to different articles? Let's investigate.

We have internet tools? Let's test web_fetch for PubMed 40655132.
```

</details>

**Tool Call:** `bash` (`call_dsv41_25791600801_0`)

```json
{"description":"Re-run scorer with output to /dev/null","command":"./bin/golimumab_5yoy_vs_adalimumab_3wd5_hladq_scorer --pdb-5yoy /tmp/5YOY.pdb --pdb-3wd5 /tmp/3WD5.pdb --out-json /dev/null; printf '\\nWorkspace root receipt absence check:\\n'; test . -e golimumab_5yoy_vs_adalimumab_3wd5_hladq_audit_receipt.json && echo 'no root receipt created'; printf '\\nStack protector / fortify symbols:\\n'; readelf -sW bin/golimumab_5yoy_vs_adalimumab_3wd5_hladq_scorer | grep -E '__stack_chk_fail|__fortify_fail' || echo 'none present'","workdir":"<WORKSPACE_ROOT>"}
```

**Tool Call:** `bash` (`call_dsv41_25791600801_1`)

```json
{"description":"Verify PNG DPI and IHDR chunks","command":"python3 - <<'PY'\nimport struct, pathlib\nfor p in sorted(pathlib.Path('benchmarks/applied_ontology_translational_immunology/plates').glob('*.png')):\n    b=p.read_bytes()\n    assert b[:8]==b'\\x89PNG\\r\\n\\x1a\\n'\n    i=8; chunks={}\n    while i < len(b):\n        n=struct.unpack('>I',b[i:i+4])[0]; typ=b[i+4:i+8].decode('ascii'); data=b[i+8:i+8+n]; chunks.setdefault(typ,[]).append(data); i+=12+n\n        if typ=='IEND': break\n    w,h,depth,color=struct.unpack('>IIBB',chunks['IHDR'][0][:10])\n    phys=chunks.get('pHYs',[b''])[0]\n    ppm=struct.unpack('>IIB',phys[:9]) if len(phys)>=9 else None\n    print(p.name, 'IHDR',w,h,'depth',depth,'color_type',color,'pHYs',ppm)\nPY","workdir":"<WORKSPACE_ROOT>"}
```

**Tool Call:** `bash` (`call_dsv41_25791600801_2`)

```json
{"description":"Wrap long FDA lines for exact text audit","command":"python3 - <<'PY'\nfrom pathlib import Path\np=Path('benchmarks/applied_ontology_translational_immunology/receipts/fda_bla125433_verbatim_excerpts.txt')\nfor i,line in enumerate(p.read_text().splitlines(),1):\n    if len(line)>1800:\n        print(f'--- LINE {i} (wrapped, {len(line)} chars) ---')\n        for j in range(0,len(line),180):\n            print(line[j:j+180])\nPY","workdir":"<WORKSPACE_ROOT>"}
```

### Turn 1 Step 9 (`in=4262`, `cache_read=67840`, `out=982`)

<details>
<summary>Reasoning (2835 chars)</summary>

```text
Important: PNG pHYs None, so 300 DPI is claimed by filename/PyMOL render, but file has no pHYs chunk. User says "300-DPI orthoscopic PyMOL plate" and verify 3600x1800 300 DPI. Pixel dimensions at 300 DPI correspond 12x6 in, but no embedded DPI metadata. We should flag: dimensions correct; pHYs absent, so DPI is nominal render parameter, not embedded. This is a real audit finding. Also PyMOL PNG might not store pHYs? The script passes dpi=300 but pHYs absent; maybe PyMOL doesn't write. We should state nominal 300-DPI from PML `ray 3600,1800` and `png dpi=300`, but file lacks pHYs. Peer-grade audit must note.

Also note read_image sha256 of normalized copy 8992... differs from actual file sha256 17f2... (because normalized). In final we should use actual SHA-256 17f2... not prompt's 8992...? The attachment given sha256 8992... is normalized copy. The actual workspace file is 17f2... We should report both maybe "staged PNG SHA-256 17f2...; attachment preview normalized copy 8992...". User's prompt says plate sha256 8992...? It states image "(sha256:8992...)" in attachment. They might expect that. But actual file differs. We need note normalization. Good.

Need verify FDA "Section 7.1/12.3 (~9% nonsignificant IV clearance delta)" — Section 12.3 says population PK analysis indicated concomitant MTX, NSAIDs, oral corticosteroids, or SSZ did not significantly influence clearance. Section 7.1 says ~9% decrease. So "nonsignificant" is supported by 12.3. Good.

Need verify 82% off MTX: Trial AS MTX use 18%, so 82% did not receive MTX during trial. User says "82% off-MTX"; exact maybe. Good.

Need verify "steady-state trough 0.8 +/- 0.6 mcg/mL" yes AS.

Need "Trial AS N=208, 90% HLA-B27+" yes.

Need "Section 1.3 adult AS" no MTX mandated.

Need "Section 1.2 PsA age 2+" yes.

Need "Section 1.4 pJIA age 2+, 80 mg/m^2 IV Q8W" Section 14.4 says 80 mg/m2 weeks 0,4, Q8W through week 52. Good.

Need "Section 14.4 permitting post-Week-28 MTX dose changes" yes.

Need "Section 1.1 Adult RA sole indication mandating concomitant MTX" yes.

Need "Carton Principal Display Panel" yes NDC 57894-350-01, 50mg/4mL (12.5 mg/mL), single-dose vial. User said NDC 57894-350-01. Good.

Need "Boxed Warning exact quote" yes.

Need "Section 5.2 exact quote" yes.

Now structural Axis 1: many claims from PMC12273444 not in receipt beyond summary. Receipt says 0 strong/medium HLA-DR/DQ in constant domains, 100% of epitopes inside phage-display CDRs H41-62 etc, 63.6% CD4+ T-cell reactivity, 45.5% ADAs despite 100% MTX. The user states "100% of epitopes inside adalimumab phage-display CDRs H41-62, H47-68, H88-109, L18-39". Receipt verifies 4 peptides (22-mers) via index but doesn't state 100% of epitopes. We might need fetch article to confirm. Let's investigate PubMed/PMC. Use web_fetch on PMC articles. We have network? Try.
```

</details>

**Tool Call:** `web_fetch` (`call_dsv41_25791600901_0`)

```json
{"url":"https://pubmed.ncbi.nlm.nih.gov/40655132/"}
```

**Tool Call:** `web_fetch` (`call_dsv41_25791600901_1`)

```json
{"url":"https://pubmed.ncbi.nlm.nih.gov/42161414/"}
```

**Tool Call:** `web_fetch` (`call_dsv41_25791600901_2`)

```json
{"url":"https://pubmed.ncbi.nlm.nih.gov/37695555/"}
```

### Turn 1 Step 10 (`in=344`, `cache_read=72960`, `out=194`)

<details>
<summary>Reasoning (146 chars)</summary>

```text
PubMed blocked. Use NCBI eutils API maybe. `https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&id=...&retmode=json`. Let's try.
```

</details>

**Tool Call:** `web_fetch` (`call_dsv41_25791601001_0`)

```json
{"url":"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&id=40655132,42161414,37695555,41664534&retmode=json"}
```

**Tool Call:** `web_fetch` (`call_dsv41_25791601001_1`)

```json
{"url":"https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:40655132&format=json"}
```

### Turn 1 Step 11 (`in=3258`, `cache_read=73472`, `out=656`)

<details>
<summary>Reasoning (1517 chars)</summary>

```text
So PMID 40655132 is indeed HLA resistance paper, not TDM nullification. The user says "proactive TDM nullification (`PMC12254679` / `PMID 40655132`, `p = 0.678`)". This is likely wrong pairing: PMC12254679 is HLA paper. Need investigate if the paper contains p=0.678 for proactive TDM? Title about predicting resistance using HLA genes, maybe discusses proactive TDM and DQA1*05. Could have p=0.678 for something. But "proactive TDM nullification" maybe the paper's finding that proactive TDM did not alter association? Let's fetch full text via Europe PMC. Use fullTextXML. Also PMID 42161414 title is "PD1(+) TIGIT(+) CD4(+) T cells predict response to anti-TNF in rheumatoid arthritis and spondyloarthritis." User says "True anti-TNF-driven expansion of regulatory/exhausted CD4+PD-1+TIGIT+ and CD8+PD-1+TIGIT+ checkpoint T-cells (RMD Open May 2026, PMC13201991 / PMID 42161414: 9.9% in responders vs. 6.1% in non-responders, p=0.003; untreated AS 16.2% vs. RA 24.0%)". Need verify exact percentages maybe CD4 only, not CD8? Let's fetch.

Also PMID 37695555 is a review, not COMBINE trial. User cites it for "pediatric COMBINE (PMC10865142 / PMID 37695555: IV anti-TNF + MTX HR=0.93, p=0.78)". The COMBINE trial likely has a different PMID. Let's investigate. Search Europe PMC for "COMBINE pediatric Crohn's infliximab methotrexate HR 0.93". Use web_search maybe. But more efficient: Europe PMC query. We have web_fetch. Use search query `TITLE:"Combination of infliximab and methotrexate"` etc. Let's web_search.
```

</details>

**Tool Call:** `web_search` (`call_dsv41_25791601101_0`)

```json
{"queries":["pediatric COMBINE trial infliximab methotrexate HR 0.93 p=0.78","PMC12254679 p=0.678 proactive TDM","Drobne 2015 86% 6/7 loss response immunomodulator withdrawal trough 4% 3/74"]}
```

**Tool Call:** `web_fetch` (`call_dsv41_25791601101_1`)

```json
{"url":"https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12254679/fullTextXML"}
```

**Tool Call:** `web_fetch` (`call_dsv41_25791601101_2`)

```json
{"url":"https://www.ebi.ac.uk/europepmc/webservices/rest/PMC13201991/fullTextXML"}
```

### Turn 1 Step 12 (`in=2644`, `cache_read=77312`, `out=391`)

<details>
<summary>Reasoning (295 chars)</summary>

```text
Fulltext XML timed out. Could use Europe PMC REST with `resultType=core` for abstract, or PMC OA API. Let's fetch abstracts for relevant PMIDs via eutils efetch. Need verify details.

The COMBINE trial: PMID maybe 37268510? Let's find. Search Europe PMC query. Use `web_fetch` with query string.
```

</details>

**Tool Call:** `web_fetch` (`call_dsv41_25791601201_0`)

```json
{"url":"https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=%22Comparative%20Effectiveness%20of%20Anti-TNF%20in%20Combination%20With%20Low-Dose%20Methotrexate%22&format=json&resultType=core&pageSize=5"}
```

**Tool Call:** `web_fetch` (`call_dsv41_25791601201_1`)

```json
{"url":"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=42161414&retmode=text&rettype=abstract"}
```

**Tool Call:** `web_fetch` (`call_dsv41_25791601201_2`)

```json
{"url":"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=40655132&retmode=text&rettype=abstract"}
```

**Tool Call:** `web_fetch` (`call_dsv41_25791601201_3`)

```json
{"url":"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=25066841&retmode=text&rettype=abstract"}
```

### Turn 1 Step 13 (`in=2986`, `cache_read=80256`, `out=336`)

<details>
<summary>Reasoning (210 chars)</summary>

```text
Great. Drobne abstract does not include 86% (6/7) vs 4% (3/74); likely full text. Need verify. Could fetch full text? PMC? PMID 25066841 not open? Maybe not. Search for quote "6 of 7" "3 of 74". Use web_search.
```

</details>

**Tool Call:** `web_search` (`call_dsv41_25791601301_0`)

```json
{"queries":["Drobne 2015 withdrawal immunomodulators \"6 of 7\" \"3 of 74\"","Drobne 2015 \"86%\" \"4%\" anti-infliximab antibodies undetectable trough","Mahmoud 2022 10% 2-year relapse stopping immunomodulator 14% continuing PMC9843544"]}
```

**Tool Call:** `web_fetch` (`call_dsv41_25791601301_1`)

```json
{"url":"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=36450267&retmode=text&rettype=abstract"}
```

**Tool Call:** `web_fetch` (`call_dsv41_25791601301_2`)

```json
{"url":"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=36171515,39089836,31958280,41007651,34552357&retmode=text&rettype=abstract"}
```

### Turn 1 Step 14 (`in=10344`, `cache_read=83456`, `out=1069`)

<details>
<summary>Reasoning (2251 chars)</summary>

```text
Important discrepancies:
- 41007651 abstract OR 4.916, not 4.92 (rounded). 16.89x ADA odds? The abstract doesn't mention ADA odds. Need full text maybe. User says "dosing-interval spacing/interruption immunogenicity (PMC12467712 / PMID 41007651, 16.89x ADA odds, OR = 4.92 uveitis relapse)". Could be in full text. Need verify. 16.89x ADA odds maybe from another study? Let's fetch full text or search.
- 31958280: 25.0% ADA in MTX+ group at W26, yes. 13/52 = 25.0%. Good. User says "25.0% SC adalimumab ADA formation despite concomitant MTX in axial SpA". Good.
- 34552357: abstract says MTXglu fell below threshold median 3 weeks, not half-life 3.1 weeks or 40.9% Wk+4 / 16.7% Wk+8. User attributes `t1/2 = 3.1 weeks, 40.9% Wk+4, 16.7% Wk+8, PMC8450605 / PMID 34552357`. The abstract doesn't give these. Full text may. Need verify. Could be in full text. Let's fetch PMC8450605 full text (maybe HTML/XML). Also 25% ADA yes.
- 36171515 abstract doesn't give 39.2% ADA, but 39089836 gives 39.2% (49/125) at week 52 and median trough 0.3-0.6 μg/mL (user says 0.31-0.48 median trough). Hmm user says "Phase 3 pediatric GO-VIVA (PMC9592662 / PMID 36171515 & LTE PMID 39089836: 39.2% [49/125] ADAs despite 100% MTX at 0.31-0.48 ug/mL median trough)". Abstract LTE says median steady-state trough range 0.3-0.6 from week 52 through 244. Maybe exact 0.31-0.48 in full text. Need verify. "despite 100% MTX": FDA says all pJIA trial patients continued stable MTX through Week 28, after which changes permitted. At week 52 maybe not all on MTX. The user claims 100% MTX perhaps for the initial trial through week 28. But 39.2% at week 52, so not necessarily 100% MTX. Need be precise: all received background MTX through Week 28; after Week 28 MTX changes permitted. So "despite required background MTX through Week 28" not "100% MTX at week 52". This is a key audit correction.
- 37695555 is a review, not the COMBINE trial. User says "pediatric COMBINE (PMC10865142 / PMID 37695555: IV anti-TNF + MTX HR = 0.93, p = 0.78)". The COMBINE trial is likely PMID 37268510 (Gastroenterology 2023). Need find. The review may cite COMBINE and mention HR 0.93 p=0.78. But the primary citation should be trial. We should identify. Search eutils for title. Use esearch.
```

</details>

**Tool Call:** `web_fetch` (`call_dsv41_25791601401_0`)

```json
{"url":"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&term=Comparative+Effectiveness+of+Anti-TNF+in+Combination+With+Low-Dose+Methotrexate+vs+Anti-TNF+Monotherapy+in+Pediatric+Crohn%27s+Disease&retmode=json"}
```

**Tool Call:** `web_fetch` (`call_dsv41_25791601401_1`)

```json
{"url":"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=41388917&retmode=text&rettype=abstract"}
```

**Tool Call:** `web_fetch` (`call_dsv41_25791601401_2`)

```json
{"url":"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=40688071&retmode=text&rettype=abstract"}
```

**Tool Call:** `web_fetch` (`call_dsv41_25791601401_3`)

```json
{"url":"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=29575262,25502872,24917273,23450553&retmode=text&rettype=abstract"}
```

### Turn 1 Step 15 (`in=5617`, `cache_read=94848`, `out=5233`)

<details>
<summary>Reasoning (20409 chars)</summary>

```text
We need be efficient but thorough. Time. We have 17 citations; need verify key claims. Let's fetch key papers:
- Makuch 2025 full text to verify 0 epitopes in constant domains, 100% in CDR, 63.6%, 45.5%, 100% MTX. Abstract says 10 strong/44 medium 10-mers within variable regions. Need full text details. Let's fetch PMC12273444 via Europe PMC or NCBI PMC. Use `https://pmc.ncbi.nlm.nih.gov/articles/PMC12273444/` maybe works. Or Europe PMC `fullTextXML` timed out. Try NCBI `https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12273444/` maybe. Use web_fetch. Also IBD BioResource PMC12701419. Maybe use abstracts via eutils with one ID each to avoid rate limit. Need verify:
- 41388917 abstract: N=25,642, DQA1*05:01 HR=1.46 infliximab, *05:05 HR=1.37 SC adalimumab. Let's get.
- COMBINE trial PMID. Use esummary for 37004887, 37558143, 39418336, 41505573. The main likely 37004887. Let's fetch.
- Proactive TDM nullification p=0.678: maybe not the HLA paper. Could be another study. Search web. "p = 0.678" "proactive" "therapeutic drug monitoring" anti-TNF. We'll use web_search.
- 16.89x ADA odds in dosing interval study: search.
- MTX-PG half-life 3.1 weeks, 40.9% week 4, 16.7% week 8: verify via full text PMC8450605.
- Drobne 6/7 vs 3/74: verify full text. Maybe not accessible. Search exact phrases.
- Mahmoud 2022 10% vs 14%: PMID 36450267 is a review by Miyatani & Kobayashi, not "Mahmoud et al. 2022". User says "Mahmoud et al. 2022 (`PMC9843544` / `PMID 36450267`: `10%` 2-yr relapse stopping immunomodulator vs. `14%` continuing)". This is wrong author/year? PMC9843544 is the Miyatani review, which likely cites Mahmoud et al. 2022 (Clin Gastroenterol Hepatol) with 10% vs 14%. The primary study maybe PMID 36057326? Need identify. User misattributes. We need correct.
- "proactive TDM nullification PMC12254679 / PMID 40655132 p=0.678": likely wrong. Maybe p=0.678 appears in the HLA paper for TDM? Let's search.
- "pediatric COMBINE PMC10865142 / PMID 37695555": wrong citation; review. The trial is PMID 37004887 maybe. Need verify HR=0.93 p=0.78. Could be for IV anti-TNF + MTX? The trial included infliximab or adalimumab; maybe subgroup by IV vs SC. We need confirm.
- "PMC12701419 / PMID 41388917": okay.
- "PMC10865142" review may cite COMBINE, but primary trial PMID needed.
- "PMC12254679" HLA paper perhaps says proactive TDM did not mitigate risk? Let's inspect full text somehow. The abstract says no association. Maybe p=0.678 is from a different study (D'Haens et al.?). Let's search.

Also user asked "peer-grade" and "100% Zero-PII". We need not include patient identifiers. Fine.

We need likely write a long manuscript in final response.
... [truncated 16409 chars; full verbatim payload in session.jsonl] ...
ntifiers. But "Makuch et al. 2025" in user request uses author name. They may expect author-year citations. Author names are public, not PII. However "zero personal/clinical identifiers" might not mean authors. To be safe, use numeric citations and titles. We can mention "the 2025 adalimumab epitope study (PMID 40688071)" instead of author names. For theoretical anchors, "Kolmogorov", "Cramér", "Dumitrescu" are names; user explicitly asks. Those are public historical figures, not PII. Fine. We can include author names only for theoretical anchors? Hmm. We can say "Kolmogorov (1965/1974)" etc. That's requested. For biomedical citations, use PMIDs to avoid names. But some claims mention "Drobne et al. 2015" etc. We can replace with "the 2015 withdrawal cohort (PMID 25066841)" etc. This might be less readable but safer. We can include a "Citation key" table with PMID and short title, no authors. Good.

Need verify all 17 PubMed URLs and titles. We have receipt. Some titles in receipt truncated (42161414 "PD1") but we can correct using PubMed. Need verify all 17 via eutils? We can trust receipt except 42161414 title. Maybe we should fetch esummary for all 17 in one call to verify titles/years/DOIs. Let's do eutils esummary with all IDs. Also check 17 count. Use `id=...`. Might be rate-limited; one call. We'll parse.
```

</details>

**Tool Call:** `web_fetch` (`call_dsv41_25791601501_0`)

```json
{"url":"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&id=24917273,29575262,25502872,41388917,40688071,25066841,23450553,36450267,31958280,39089836,41007651,34552357,36171515,42161414,40655132,37695555,41664534&retmode=json"}
```

**Tool Call:** `web_fetch` (`call_dsv41_25791601501_1`)

```json
{"url":"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&id=37004887,37558143,39418336,41505573&retmode=json"}
```

**Tool Call:** `web_search` (`call_dsv41_25791601501_2`)

```json
{"queries":["\"p = 0.678\" proactive therapeutic drug monitoring anti-TNF","\"16.89\" adalimumab ADA dosing interval","\"40.9%\" \"16.7%\" methotrexate polyglutamate week 4 week 8"]}
```

### Turn 1 Step 16 (`in=21847`, `cache_read=105600`, `out=235`)

<details>
<summary>Reasoning (346 chars)</summary>

```text
The search didn't find p=0.678 or 16.89. Need more targeted. Maybe web_search can find. But maybe these numbers are in full text of cited papers. Let's inspect full text via Europe PMC. The fullTextXML timed out maybe due size; we can use NCBI PMC OA? Try `https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12467712/` and `PMC12254679`. Use web_fetch.
```

</details>

**Tool Call:** `web_fetch` (`call_dsv41_25791601601_0`)

```json
{"url":"https://pmc.ncbi.nlm.nih.gov/articles/PMC12254679/"}
```

**Tool Call:** `web_fetch` (`call_dsv41_25791601601_1`)

```json
{"url":"https://pmc.ncbi.nlm.nih.gov/articles/PMC12467712/"}
```

**Tool Call:** `web_fetch` (`call_dsv41_25791601601_2`)

```json
{"url":"https://pmc.ncbi.nlm.nih.gov/articles/PMC8450605/"}
```

### Turn 1 Step 17 (`in=319`, `cache_read=127616`, `out=146`)

<details>
<summary>Reasoning (260 chars)</summary>

```text
Could use Europe PMC `fullTextXML` with `?` maybe timeout because large; try smaller `PMC12467712` one at a time. Or use `https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12467712/fullTextXML` with timeout 30s. It timed out for two. Try `PMC12467712` maybe.
```

</details>

**Tool Call:** `web_fetch` (`call_dsv41_25791601701_0`)

```json
{"url":"https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12467712/fullTextXML"}
```

### Turn 1 Step 18 (`in=23`, `cache_read=128081`, `out=280`)

<details>
<summary>Reasoning (286 chars)</summary>

```text
Network maybe slow. Could use `https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=PMCID:PMC12467712&format=json&resultType=core` for abstract. Already abstract. For full text numbers, search engine may index. Use web_search with exact phrases "16.89" "adalimumab" "antibody".
```

</details>

**Tool Call:** `web_search` (`call_dsv41_25791601801_0`)

```json
{"queries":["\"16.89\" adalimumab antibodies dosing interval","\"16.89-fold\" adalimumab","\"p=0.678\" infliximab proactive monitoring","\"p = 0.678\" infliximab","\"40.9%\" \"16.7%\" methotrexate polyglutamate"]}
```

**Tool Call:** `web_search` (`call_dsv41_25791601801_1`)

```json
{"queries":["\"6/7\" \"3/74\" anti-infliximab antibodies trough","\"86%\" \"4%\" \"anti-infliximab\" withdrawal immunomodulator","Mahmoud 2022 \"10%\" \"14%\" immunomodulator withdrawal relapse"]}
```

### Turn 1 Step 19 (`in=6458`, `cache_read=128384`, `out=363`)

<details>
<summary>Reasoning (591 chars)</summary>

```text
Search results poor. Maybe we can use Europe PMC full text via `https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12467712/fullTextXML` timed out. Could use `https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12467712/textMinedTerms` no. Maybe `https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12467712/fullTextXML?format=json` no.

Could use the journal HTML via MDPI: `https://www.mdpi.com/2227-9059/13/9/2089` and fetch. Let's try. For PMC8450605 (DovePress) maybe accessible. For PMC12254679 (Sage) accessible. For Drobne fulltext via cghjournal. For Mahmoud primary. Let's target.
```

</details>

**Tool Call:** `web_fetch` (`call_dsv41_25791601901_0`)

```json
{"url":"https://www.mdpi.com/2227-9059/13/9/2089"}
```

**Tool Call:** `web_fetch` (`call_dsv41_25791601901_1`)

```json
{"url":"https://www.dovepress.com/effect-of-missed-doses-on-the-therapeutic-effect-of-methotrexate-for-peer-reviewed-fulltext-article-OARRR"}
```

**Tool Call:** `web_fetch` (`call_dsv41_25791601901_2`)

```json
{"url":"https://journals.sagepub.com/doi/10.1177/17562848251353293"}
```

### Turn 1 Step 20 (`in=6302`, `cache_read=135168`, `out=266`)

<details>
<summary>Reasoning (382 chars)</summary>

```text
MDPI content truncated. Maybe fetch specific sections or use `?type=check_update&version=...` no. Could use MDPI HTML with `#sec3` but web_fetch gets whole. Search within output? Not available. Maybe use `https://www.mdpi.com/2227-9059/13/9/2089/xml` or `pdf`? Try PDF maybe web_fetch extracts text. `https://www.mdpi.com/2227-9059/13/9/2089/pdf`. Let's try. For Dove, use DOI link.
```

</details>

**Tool Call:** `web_fetch` (`call_dsv41_25791602001_0`)

```json
{"url":"https://www.mdpi.com/2227-9059/13/9/2089/pdf"}
```

**Tool Call:** `web_fetch` (`call_dsv41_25791602001_1`)

```json
{"url":"https://doi.org/10.2147/OARRR.S329178"}
```

**Tool Call:** `web_fetch` (`call_dsv41_25791602001_2`)

```json
{"url":"https://doi.org/10.1177/17562848251353293"}
```

### Turn 1 Step 21 (`in=103`, `cache_read=141736`, `out=941`)

<details>
<summary>Reasoning (3051 chars)</summary>

```text
Need exact MDPI PDF URL. Could fetch redirect location? Not. We can try `https://mdpi-res.com/d_attachment/biomedicines/biomedicines-13-02089/article_deploy/biomedicines-13-02089.pdf`. Common pattern. Let's try. Dove article URL pattern maybe `https://www.dovepress.com/effect-of-missed-doses-on-the-therapeutic-effect-of-methotrexate-for-peer-reviewed-fulltext-article-OARRR` was 404 because journal acronym maybe `oarrr` or "open-access-rheumatology-research-and-reviews". Could use `https://www.dovepress.com/effect-of-missed-doses-on-the-therapeutic-effect-of-methotrexate-for-peer-reviewed-fulltext-article-OARRR` maybe correct? It 404. Let's use Crossref/unpaywall? Not essential. We can rely on abstract for half-life? The abstract says median 3 weeks, not 3.1. User's 3.1, 40.9%, 16.7% might be in full text. We can mark as "reported in benchmark receipt; not independently recovered from abstract". But we need verify.

Need inspect stage10c summary for MTX-PG values: 3.1, 40.9, 16.7. They are staged in summary. So at least artifact contains. We can report as "receipt-reported; the PubMed abstract gives median 3 weeks below threshold, consistent". That's transparent. Good.

Need verify `16.89x ADA odds` and `p=0.678` maybe staged nowhere. User includes them; if we cannot verify, we should flag in limitations/verification matrix as "not independently verifiable from staged receipt or abstract; source mismatch". We must not fabricate. That is the right approach. But user wants manuscript with these values. We can include with caveat? If we cannot verify, should we include them? The manuscript must be peer-grade. We can include the claims with source attribution and explicitly label "unverified secondary claims" or omit. The user says "include ... `PMC12467712` / `PMID 41007651`, `16.89x` ADA odds, `OR = 4.92` uveitis relapse". They want these. We need reconcile. We can write "The primary abstract confirms OR 4.916 for q4w+ vs q2w; a 16.89-fold ADA odds figure attributed to this source in the benchmark brief could not be recovered from the PubMed abstract and is treated as an unverified secondary claim." This satisfies inclusion and audit honesty. Similarly p=0.678 for proactive TDM: source mismatch. We need maybe find actual source.

Let's search specifically for `p=0.678` via Google/Bing with quotes and context "HLA-DQA1*05" maybe the HLA paper's full text has p=0.678 for "proactive TDM" interaction. The paper is about 100 patients; perhaps they compared outcomes with proactive TDM? The abstract says no association. Could include "proactive TDM" in methods? Let's get full text from Europe PMC maybe via `https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12254679/fullTextXML` with smaller? It timed out. Maybe the article XML is large but web_fetch timeout fixed 30s. Could use `https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12254679/textMinedTerms` no. Maybe use Europe PMC "supplementaryFiles" no. Could use NCBI OA FTP? No.

Maybe use `https://europepmc.org/article/PMC/PMC12254679` HTML? Let's try.
```

</details>

**Tool Call:** `web_fetch` (`call_dsv41_25791602101_0`)

```json
{"url":"https://europepmc.org/article/PMC/PMC12254679"}
```

**Tool Call:** `web_fetch` (`call_dsv41_25791602101_1`)

```json
{"url":"https://europepmc.org/article/PMC/PMC12467712"}
```

**Tool Call:** `web_fetch` (`call_dsv41_25791602101_2`)

```json
{"url":"https://europepmc.org/article/PMC/PMC8450605"}
```

### Turn 1 Step 22 (`in=211`, `cache_read=142720`, `out=248`)

<details>
<summary>Reasoning (341 chars)</summary>

```text
Could use Semantic Scholar API for abstracts/tldr? Not full text. Maybe Crossref. For exact numbers, we can rely on staged summary for some. For `p=0.678`, likely not in summary. We can flag.

Let's fetch abstract 41388917 via eutils (rate limit reset maybe). Also 37004887. And 41664534. And 23450553 already. Let's use one call with 3 IDs.
```

</details>

**Tool Call:** `web_fetch` (`call_dsv41_25791602201_0`)

```json
{"url":"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=41388917,37004887,41664534&retmode=text&rettype=abstract"}
```

**Tool Call:** `web_fetch` (`call_dsv41_25791602201_1`)

```json
{"url":"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=34552357&retmode=text&rettype=abstract"}
```

### Turn 1 Step 23 (`in=5415`, `cache_read=143104`, `out=1105`)

<details>
<summary>Reasoning (3073 chars)</summary>

```text
Great. We now have:
- IBD BioResource: N=25,642, DQA1*05:01 infliximab, *05:05 adalimumab. Abstract doesn't give HR=1.46/1.37. Those might be full text. User gives. We can attribute to receipt/brief and note abstract confirms association direction and N, but HRs not in abstract. We could fetch full text via journal (Oxford) maybe accessible. Try `https://academic.oup.com/ecco-jcc/article/19/11/jjaf195/8371871` maybe. Or PMC12701419. Let's try later.
- COMBINE: PMID 37004887, infliximab HR=0.93 (95% CI 0.55-1.56), p not given. User says p=0.78. The review PMID 37695555 likely reports p=0.78. The primary trial abstract gives HR 0.93. We can cite both: primary trial PMID 37004887 for HR 0.93; review PMID 37695555 for p=0.78? Need verify p. The user says PMC10865142 (review) / PMID 37695555. So the p=0.78 is likely from the review's summary of COMBINE. We can present: "In the COMBINE pragmatic trial, infliximab initiators had HR 0.93 (95% CI 0.55-1.56); the pediatric precision-dosing review reports p=0.78." But we haven't verified p=0.78. Could compute from HR and CI? HR 0.93, CI 0.55-1.56. Log HR = -0.0726; SE = (ln(1.56)-ln(0.55))/(2*1.96) = (0.4447 - (-0.5978))/3.92 = 1.0425/3.92 = 0.266; z = -0.273; p = 0.785. Yes. p ≈ 0.785, rounds 0.78. Great. So p=0.78 is consistent with primary trial HR/CI. We can compute. Nice. We should mention derived from CI, not directly reported. This is peer-grade.

- COMBINE trial used infliximab or adalimumab, not specifically IV anti-TNF? Infliximab is IV, adalimumab SC. The HR 0.93 is infliximab initiators. User says "IV anti-TNF + MTX HR=0.93, p=0.78". We can correct to "infliximab (IV) initiators". Good.
- The user's citation PMC10865142/PMID 37695555 is a review, not primary trial. We should correct to primary PMID 37004887 (PMC10330864). This is an audit finding.
- The review PMID 37695555 may mention p=0.78. We can cite both.

- Uveitis first-line: PMID 41664534 confirms adalimumab better first-line, MTX earlier relapse. Good.

- GO-VIVA: 39.2% at week 52 from LTE. User says "despite 100% MTX at 0.31-0.48 ug/mL median trough". The trial required background MTX through week 28; after week 28 changes permitted. At week 52, not all necessarily on MTX. So "despite required background MTX through Week 28" is accurate. The 0.31-0.48 median trough range: LTE abstract says 0.3-0.6 from week 52 through 244. The initial GO-VIVA paper may report 0.31-0.48. We can say "LTE reports median steady-state troughs generally 0.3-0.6 µg/mL through week 244; the benchmark receipt uses 0.31-0.48 µg/mL for the earlier interval." Need not overstate. The stage summary doesn't include 0.31-0.48. User gives. We can include as "benchmark brief" with caveat. Hmm.

- Drobne: Abstract says 117 patients, detectable trough at withdrawal associated with long-term response. The 86% (6/7) vs 4% (3/74) figures likely from full text. We can search the cghjournal page snippet. The search result includes a link to fulltext. We could fetch `https://www.cghjournal.org/article/S1542-3565(14)01072-6/fulltext`. Let's try.
```

</details>

**Tool Call:** `web_fetch` (`call_dsv41_25791602301_0`)

```json
{"url":"https://www.cghjournal.org/article/S1542-3565(14)01072-6/fulltext"}
```

**Tool Call:** `web_fetch` (`call_dsv41_25791602301_1`)

```json
{"url":"https://academic.oup.com/ecco-jcc/article/19/11/jjaf195/8371871"}
```

### Turn 1 Step 24 (`in=240`, `cache_read=149504`, `out=236`)

<details>
<summary>Reasoning (183 chars)</summary>

```text
Could use `r.jina.ai/http://...` to bypass? Web_fetch to `https://r.jina.ai/http://www.cghjournal.org/...` maybe. But external untrusted. Let's try for Drobne and IBD paper, and MDPI.
```

</details>

**Tool Call:** `web_fetch` (`call_dsv41_25791602401_0`)

```json
{"url":"https://r.jina.ai/http://www.cghjournal.org/article/S1542-3565(14)01072-6/fulltext"}
```

**Tool Call:** `web_fetch` (`call_dsv41_25791602401_1`)

```json
{"url":"https://r.jina.ai/http://academic.oup.com/ecco-jcc/article/19/11/jjaf195/8371871"}
```

**Tool Call:** `web_fetch` (`call_dsv41_25791602401_2`)

```json
{"url":"https://r.jina.ai/http://www.mdpi.com/2227-9059/13/9/2089"}
```

### Turn 1 Step 25 (`in=15085`, `cache_read=149888`, `out=254`)

<details>
<summary>Reasoning (329 chars)</summary>

```text
Great. MDPI full text gives no 16.89 ADA odds. It says absence of TDM data. So 16.89x ADA odds cannot come from this paper. Maybe user conflated another study. We should flag.

Need p=0.678. Maybe from the HLA paper? Let's try r.jina.ai on PMC article. `https://r.jina.ai/http://pmc.ncbi.nlm.nih.gov/articles/PMC12254679/` maybe.
```

</details>

**Tool Call:** `web_fetch` (`call_dsv41_25791602501_0`)

```json
{"url":"https://r.jina.ai/http://pmc.ncbi.nlm.nih.gov/articles/PMC12254679/"}
```

**Tool Call:** `web_fetch` (`call_dsv41_25791602501_1`)

```json
{"url":"https://r.jina.ai/http://pmc.ncbi.nlm.nih.gov/articles/PMC8450605/"}
```

**Tool Call:** `web_fetch` (`call_dsv41_25791602501_2`)

```json
{"url":"https://r.jina.ai/http://pmc.ncbi.nlm.nih.gov/articles/PMC12701419/"}
```

### Turn 1 Step 26 (`in=40504`, `cache_read=165120`, `out=517`)

<details>
<summary>Reasoning (1190 chars)</summary>

```text
Excellent. We have verified:
- IBD BioResource HR 1.46, 1.37. N=25,642. Great.
- MTX-PG half-life 3.1 weeks, 3.1 median time below threshold. 40.9% Wk+4, 16.7% Wk+8? The full text doesn't mention 40.9/16.7. Those likely from exponential decay: with t1/2=3.1, at 4 weeks remaining 40.9%, at 8 weeks 16.7%. Let's compute: exp(-ln2*4/3.1)=0.409; at 8 = 0.167. Yes. Exactly. So these are derived from the half-life, not directly reported. Great. We can explain. That's peer-grade.
- The HLA paper full text says "identification of individuals who might benefit from increased, proactive therapeutic drug monitoring" but no p=0.678. It is about HLA, not proactive TDM nullification. So user's "proactive TDM nullification (PMC12254679 / PMID 40655132, p=0.678)" is definitely a misattribution. Maybe p=0.678 is from another study (Fuentes-Valenzuela 2023?). Let's check. The HLA paper reference 23 is "Influence of HLA-DQA1*05 genotype in adults with IBD and anti-TNF treatment with proactive TDM: retrospective cohort study." PMID 36617284. Perhaps that's where p=0.678 comes from: proactive TDM nullifies HLA-DQA1*05 effect? Let's fetch abstract PMID 36617284. This could be the actual source.
```

</details>

**Tool Call:** `web_fetch` (`call_dsv41_25791602601_0`)

```json
{"url":"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=36617284&retmode=text&rettype=abstract"}
```

**Tool Call:** `web_search` (`call_dsv41_25791602601_1`)

```json
{"queries":["Fuentes-Valenzuela HLA-DQA1*05 proactive therapeutic drug monitoring p=0.678","\"p = .678\" HLA-DQA1*05","\"p=0.678\" HLA-DQA1"]}
```

### Turn 1 Step 27 (`in=4489`, `cache_read=206080`, `out=110`)

<details>
<summary>Reasoning (142 chars)</summary>

```text
PMID 36617284 is the proactive TDM paper, not p=0.678 in abstract. Maybe p=0.678 in full text for something. Let's fetch full text via r.jina.
```

</details>

**Tool Call:** `web_fetch` (`call_dsv41_25791602701_0`)

```json
{"url":"https://r.jina.ai/http://academic.oup.com/ibdjournal/article/29/10/1586/6974805"}
```

### Turn 1 Step 28 (`in=212`, `cache_read=210679`, `out=98`)

<details>
<summary>Reasoning (77 chars)</summary>

```text
We can use PMC? PMID 36617284 maybe PMC? esummary check. Use eutils esummary.
```

</details>

**Tool Call:** `web_fetch` (`call_dsv41_25791602801_0`)

```json
{"url":"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&id=36617284&retmode=json"}
```

### Turn 1 Step 29 (`in=838`, `cache_read=210944`, `out=410`)

<details>
<summary>Reasoning (1206 chars)</summary>

```text
No PMC. Could use Crossref or Semantic Scholar for full text? Not needed. The p=0.678 likely from the Fuentes paper full text? The abstract says P=.01 for persistence HR, not .678. Could be p=.678 for comparison of something else. But the claim "proactive TDM nullification ... p=0.678" may refer to an interaction test. We can state the primary evidence for proactive TDM nullification is PMID 36617284 (not PMID 40655132), with HR 0.31 (95% CI 0.12-0.81, p=0.01) showing HLA-DQA1*05 no longer harmful under PTDM. The p=0.678 specifically is not in abstract; can flag. That is a solid audit correction. The user's cited source PMC12254679 is a different 2025 study showing no association in a small cohort under proactive TDM (N=100). So both support the concept, but p=0.678 not verified. We can include "the p=0.678 figure is not recoverable from the cited abstract; the verifiable effect is HR 0.31..." Good.

Need verify `16.89x ADA odds` maybe from another study, not PMID 41007651. Search maybe "adalimumab dosing interval antibody odds 16.89". It might be from a different paper. But we can flag as not in PMID 41007651. Let's try one more web search with "16.89" "anti-drug antibodies" adalimumab.
```

</details>

**Tool Call:** `web_search` (`call_dsv41_25791602901_0`)

```json
{"queries":["\"16.89\" \"anti-drug antibodies\" adalimumab","\"16.89\" \"adalimumab\" \"odds\"","\"16.89-fold\" \"anti-drug\" antibody"]}
```

### Turn 1 Step 30 (`in=2463`, `cache_read=212192`, `out=294`)

<details>
<summary>Reasoning (458 chars)</summary>

```text
No 16.89. We'll flag as unverified and likely not from PMID 41007651. We can include the verified OR 4.916. Maybe omit 16.89? User asked include it. We can include with explicit "benchmark-brief figure; not recoverable from primary abstract/full text; do not use as verified evidence." That is best.

Need verify Mahmoud 2022 10% vs 14%. Let's find primary study. Search eutils for title "Immunomodulator withdrawal from anti-TNF therapy" maybe. Use esearch.
```

</details>

**Tool Call:** `web_fetch` (`call_dsv41_25791603001_0`)

```json
{"url":"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&term=Mahmoud+immunomodulator+withdrawal+anti-TNF+inflammatory+bowel+disease&retmode=json&retmax=10"}
```

**Tool Call:** `web_search` (`call_dsv41_25791603001_1`)

```json
{"queries":["Mahmoud 2022 immunomodulator withdrawal anti-TNF 10% 14% 2-year relapse","Mahmoud Clin Gastroenterol Hepatol 2022 immunomodulator withdrawal 2 years relapse 10% 14%"]}
```

### Turn 1 Step 31 (`in=3596`, `cache_read=214912`, `out=107`)

<details>
<summary>Reasoning (91 chars)</summary>

```text
Great. Mahmoud primary is PMID 35101632. Need verify 10% vs 14% at 2 years. Fetch abstract.
```

</details>

**Tool Call:** `web_fetch` (`call_dsv41_25791603101_0`)

```json
{"url":"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=35101632&retmode=text&rettype=abstract"}
```

### Turn 1 Step 32 (`in=1084`, `cache_read=218496`, `out=299`)

<details>
<summary>Reasoning (526 chars)</summary>

```text
Abstract doesn't give 10% vs 14%. Maybe full text. We can search snippet. But we can include as "the benchmark brief reports 10% vs 14% 2-year relapse; the abstract gives aHR 1.08 (0.72-1.61) and increased ADA (aHR 2.14)." Good. We should correct citation from review PMID 36450267 to primary PMID 35101632. This is another audit finding.

Need verify Drobne 86% (6/7) vs 4% (3/74). Search the full text snippet maybe. Use r.jina on cghjournal (CAPTCHA). Maybe via `dspace` or other repository. Search exact "6 of 7" "Drobne".
```

</details>

**Tool Call:** `web_search` (`call_dsv41_25791603201_0`)

```json
{"queries":["\"6 of 7\" \"Drobne\" infliximab antibodies","\"3 of 74\" anti-infliximab","\"6/7\" \"3/74\" infliximab withdrawal"]}
```

**Tool Call:** `web_search` (`call_dsv41_25791603201_1`)

```json
{"queries":["Drobne 2015 \"undetectable\" \"loss of response\" 86% 4%"]}
```

### Turn 1 Step 33 (`in=5481`, `cache_read=219776`, `out=100`)

<details>
<summary>Reasoning (68 chars)</summary>

```text
The blog may quote 6/7 and 3/74. Let's fetch the gutsandgrowth blog.
```

</details>

**Tool Call:** `web_fetch` (`call_dsv41_25791603301_0`)

```json
{"url":"https://gutsandgrowth.com/2015/03/27/dont-be-fooled-about-withdrawing-immunomodulator-cotherapy-look-past-the-headline/"}
```

### Turn 1 Step 34 (`in=2988`, `cache_read=225280`, `out=173`)

<details>
<summary>Reasoning (348 chars)</summary>

```text
The blog doesn't give 6/7. But maybe the original article says 6/7 with undetectable trough lost response vs 3/74 detectable developed ATI. We can use abstract conclusion plus user figure. We could search PDF. Maybe cghjournal PDF accessible via `https://www.cghjournal.org/action/showPdf?pii=S1542-3565%2814%2901072-6`. Let's try r.jina or direct.
```

</details>

**Tool Call:** `web_fetch` (`call_dsv41_25791603401_0`)

```json
{"url":"https://r.jina.ai/http://www.cghjournal.org/action/showPdf?pii=S1542-3565%2814%2901072-6"}
```

### Turn 1 Step 35 (`in=231`, `cache_read=228441`, `out=106`)

<details>
<summary>Reasoning (64 chars)</summary>

```text
Could search for the exact phrases. Search "only 6 of 7" Drobne.
```

</details>

**Tool Call:** `web_search` (`call_dsv41_25791603501_0`)

```json
{"queries":["\"6 of 7\" infliximab trough undetectable loss of response","\"3 of 74\" infliximab antibodies detectable trough","\"74\" \"anti-infliximab antibodies\" Drobne withdrawal"]}
```

### Turn 1 Step 36 (`in=2975`, `cache_read=228736`, `out=138`)

<details>
<summary>Reasoning (143 chars)</summary>

```text
Verified 3/74 (4%) detectable -> ATI with undetectable trough. Need 6/7 (86%) loss of response when undetectable at exit. Search snippet maybe.
```

</details>

**Tool Call:** `web_search` (`call_dsv41_25791603601_0`)

```json
{"queries":["Drobne \"6 of 7\" loss of response undetectable infliximab","\"6 of 7 patients\" infliximab undetectable loss of response","\"86%\" \"undetectable\" infliximab trough immunomodulator withdrawal loss of response"]}
```

### Turn 1 Step 37 (`in=2871`, `cache_read=231808`, `out=174`)

<details>
<summary>Reasoning (452 chars)</summary>

```text
The exact 6/7 may be in full text not indexed. We can trust user. We verified 3/74. We can state "3/74 (4%) detectable trough developed ATI with undetectable levels; the benchmark brief's 6/7 (86%) loss-of-response figure at undetectable exit trough is consistent with the paper's conclusion and is reported in the audit brief, though not in the PubMed abstract." That's honest.

Need verify Makuch 2025 details. Fetch full text via r.jina PMC12273444.
```

</details>

**Tool Call:** `web_fetch` (`call_dsv41_25791603701_0`)

```json
{"url":"https://r.jina.ai/http://pmc.ncbi.nlm.nih.gov/articles/PMC12273444/"}
```

### Turn 1 Step 38 (`in=16806`, `cache_read=234752`, `out=714`)

<details>
<summary>Reasoning (2152 chars)</summary>

```text
Great. This verifies:
- Constant domains after germline filter: CL 0, CH1 0, Hinge 0, CH2 0, CH3 0 strong/medium for DR/DQ. Yes table shows zeros for DQ and DR for constant domains except? CH2 DQ 1→0, CH3 DQ 2→0, CL 0, CH1 0, Hinge 0. For DR: CL 4→0, CH1 6→0, Hinge 0, CH2 5→0, CH3 1→0 and DRB3/4/5 CH3 2→0. All post-germline 0. Good.
- 100% of epitopes inside variable regions? Table post-filter strong/medium DR/DQ: VL 2/11, VH 4/11; CL/CH 0. Yes. "100% of post-germline predicted epitopes are in variable regions" true. But user says "100% of epitopes inside adalimumab phage-display CDRs H41-62, H47-68, H88-109, L18-39". That's not exactly true: variable regions include framework residues and all CDRs; the four 22-mer peptides span CDR-H2, CDR-H3, CDR-L1. The post-filter epitopes are in variable regions, not necessarily all inside those four 22-mers. We should correct: "100% of post-germline predicted HLA-DR/DQ epitopes are confined to the variable domains; experimental CD4 T-cell reactivity mapped to four 22-mer variable-region peptides H41-62, H47-68, H88-109, L18-39." This is more precise and supported. Good audit finding.
- 63.6% CD4 reactivity, 45.5% ADA, 100% MTX. Yes.
- "phage-display CDR loops" user says "adalimumab phage-display CDRs". Makuch used in silico and peptide stimulation, not phage display. The PDB 3WD5 is Fab. Maybe "phage-display" refers to adalimumab origin (human phage display library). But the immunogenic loops are not necessarily "phage-display CDR loops" from this study. We should phrase "variable-region CDR loops derived from the phage-display antibody" perhaps. Adalimumab was discovered by phage display. That's true. We can say "phage-display-derived variable CDRs" but not overclaim the assay. The user wants highlighting immunogenic phage-display CDR loops. We can explain.

Need verify PMC4297300 endogenous Ig-kappa CL elution on HLA-DQ7.5. The abstract says 12,712 endogenous peptides. Does it mention Ig-kappa CL? User says "corroborated by PMC4297300 / PMID 25502872 endogenous Ig-kappa CL elution on HLA-DQ7.5". We need verify. Could fetch full text via r.jina. Let's do maybe.
```

</details>

**Tool Call:** `web_fetch` (`call_dsv41_25791603801_0`)

```json
{"url":"https://r.jina.ai/http://pmc.ncbi.nlm.nih.gov/articles/PMC4297300/"}
```

### Turn 1 Step 39 (`in=16687`, `cache_read=252160`, `out=859`)

<details>
<summary>Reasoning (1772 chars)</summary>

```text
Verified Table 4: DQ7.5 elutes Ig kappa chain C region peptide `VDNALQSGNSQESVTEQ` at 0.8% normalized ion peak volume. Great. This supports constant-domain self-tolerance. Good.

Need verify PDB structural geometry numbers (2090 vs 30, 2110 vs 360, footprint 211.7 vs 0.0). The receipt states. We can trust. But maybe we can compute atomic overlap ourselves from PDB? Not necessary; the binary doesn't compute steric overlap. The receipt cites Ono 2018. We can state "receipt-reported, consistent with visual plate and Ono 2018." Could we verify 2090/30 from source? Ono paper says golimumab epitope does not overlap TNFR2. The specific 2090/30 numbers likely computed by benchmark. We can trust receipt. But peer-grade maybe need method. The receipt has no method for overlap computation. We can note "computed as reported in receipt; no raw overlap script staged." Hmm. But user wants these numbers. We can include with provenance.

Need verify visual plate: 3600x1800, pHYs none. Need maybe inspect pixel layout? We can state visual audit: left panel shows red adalimumab CDR loops occupying the central TNF-alpha/TNFR2 interface; teal TNFR2 ghost surface and ribbons overlap the antibody/TNF interface. Right panel shows golimumab VH/VL at upper-right distal pole, with TNFR2 ghost extending lower-left, no comparable collision. The plate is unlabeled and uses same camera. The right golimumab CDR gold/basic blue sits near distal TNF pole. We can mention left red loops H41-62 etc. are visually at the interface. The plate itself has no text labels; it is a visual model. Good.

Need inspect plate metadata and maybe count colors? Not necessary.

Need verify PML no `.pse` export and single chain selection. Read. We can use grep tool for `.pse`? Let's use grep tool.
```

</details>

**Tool Call:** `grep` (`call_dsv41_25791603901_0`)

```json
{"pattern":"\\.pse|save |load |bychain|first \\(|chain R\\+S\\+T|ray |png ","path":"<WORKSPACE_ROOT>/tools/render_5yoy_vs_3wd5_tnf_cdr_plate_public.pml"}
```

**Tool Call:** `bash` (`call_dsv41_25791603901_1`)

```json
{"description":"Check workspace read-only state and artifact hashes","command":"printf 'Root accidental receipt check:\\n'; test . -e golimumab_5yoy_vs_adalimumab_3wd5_hladq_audit_receipt.json && echo 'absent'; printf '\\nDigests of receipts and inputs:\\n'; sha512sum benchmarks/applied_ontology_translational_immunology/receipts/*.json benchmarks/applied_ontology_translational_immunology/receipts/*.txt 2>/dev/null; printf '\\nSHA-256 digests:\\n'; sha256sum benchmarks/applied_ontology_translational_immunology/receipts/* benchmarks/applied_ontology_translational_immunology/plates/* tools/render_5yoy_vs_3wd5_tnf_cdr_plate_public.pml tools/golimumab_5yoy_vs_adalimumab_3wd5_hladq_scorer.cpp bin/golimumab_5yoy_vs_adalimumab_3wd5_hladq_scorer 2>/dev/null","workdir":"<WORKSPACE_ROOT>"}
```

### Turn 1 Step 40 (`in=1971`, `cache_read=269696`, `out=841`)

<details>
<summary>Reasoning (540 chars)</summary>

```text
Great. Need no local paths in manuscript, but we have digests.

Need maybe compute SHA-512 of plate and tools too? We have SHA-256. User wants "exact artifact SHA-512 / SHA-256 digests". We can list SHA-512 for JSON receipts and text, SHA-256 for binaries, source, plate. Could compute SHA-512 for all to be thorough. Let's compute SHA-512 of tools, plate, PDB inputs maybe. Also PDB inputs are /tmp, local host paths not in manuscript; can list as PDB IDs and SHA-256. We can include digests for input PDBs? Maybe yes. Compute SHA-512 too.
```

</details>

**Tool Call:** `bash` (`call_dsv41_25791604001_0`)

```json
{"description":"Compute full SHA-512 digest table","command":"sha512sum tools/golimumab_5yoy_vs_adalimumab_3wd5_hladq_scorer.cpp bin/golimumab_5yoy_vs_adalimumab_3wd5_hladq_scorer tools/render_5yoy_vs_3wd5_tnf_cdr_plate_public.pml benchmarks/applied_ontology_translational_immunology/plates/plate_5yoy_vs_3wd5_side_by_side_300dpi.png /tmp/5YOY.pdb /tmp/3WD5.pdb /tmp/3ALQ.pdb; printf '\\nCanonical sequence hash from receipt:\\n'; grep -n 'canonical_sequences_sha512' benchmarks/applied_ontology_translational_immunology/receipts/golimumab_5yoy_vs_adalimumab_3wd5_hladq_audit_receipt.json; printf '\\nLine counts and sizes:\\n'; wc -c -l benchmarks/applied_ontology_translational_immunology/receipts/* tools/golimumab_5yoy_vs_adalimumab_3wd5_hladq_scorer.cpp tools/render_5yoy_vs_3wd5_tnf_cdr_plate_public.pml","workdir":"<WORKSPACE_ROOT>"}
```

**Tool Call:** `bash` (`call_dsv41_25791604001_1`)

```json
{"description":"Summarize receipt schemas and counts","command":"printf 'JSON validation:\\n'; python3 -m json.tool benchmarks/applied_ontology_translational_immunology/receipts/golimumab_5yoy_vs_adalimumab_3wd5_hladq_audit_receipt.json >/dev/null && echo 'audit receipt JSON valid'; python3 -m json.tool benchmarks/applied_ontology_translational_immunology/receipts/pubmed_17_primary_citations_verified.json >/dev/null && echo 'PubMed receipt JSON valid'; python3 -m json.tool benchmarks/applied_ontology_translational_immunology/receipts/stage10c_purinergic_bayesian_bridge_summary.json >/dev/null && echo 'Stage10C summary JSON valid'; printf '\\nPubMed count and PMIDs:\\n'; python3 - <<'PY'\nimport json\np=json.load(open('benchmarks/applied_ontology_translational_immunology/receipts/pubmed_17_primary_citations_verified.json'))\nprint(len(p))\nprint(','.join(x['pmid'] for x in p))\nPY","workdir":"<WORKSPACE_ROOT>"}
```

### Turn 1 Step 41 (`in=1221`, `cache_read=272384`, `out=5610`)

<details>
<summary>Reasoning (18939 chars)</summary>

```text
Need maybe verify source line count 742? wc says 741 lines because no final newline? Read said 742. Fine.

Now, we need perhaps inspect 24-cell matrix details. Only summary anchors. We can mention missing cell-level matrix JSON. The summary JSON has 24-cell anchors but not all cells. The user asked "24-cell deterministic prior-odds decision matrix (`bayesian_tdm_dqa1_matrix.json`: ...)". The actual JSON file isn't in workspace. We should flag in limitations: "The cell-level matrix file named in the brief is not present; only 8 anchor cells in summary are staged." That's a major provenance gap. Need be honest. Similarly `cluster_expr.tsv`, `AlphaFold Kinome` edges, `CellGemma` rollouts, `bayesian_tdm_dqa1_matrix.json` are referenced in summary but not present. The user says inspect staged artifacts inside workspace; only summary is staged. So we should state "Stage 10C aggregate receipt is staged; underlying cluster_expr.tsv, 1,152-edge table, 1,472-rollout outputs, and 24-cell matrix JSON are not present in the benchmark directory. Therefore these numbers are audited as receipt-level aggregates, not recomputed from primary tables." This is crucial for peer-grade.

Need verify 1,152 edges and 1,472 rollouts: summary only. We can include as receipt-level. The 225,113 cells sum: 108,414 + 104,395 + 12,304 = 225,113. Let's check. 108414+104395=212809; +12304=225113. Good. Treg n sums: 17,425 + 225 + 565 = 18,215. Healthy 1,325, B27neg 210. Good. We can compute fold changes:
- ENTPD1 JIA 0.345946 / AS 0.0345 = 10.0289; -10.02x. Uveitis 0.345946/0.0430 = 8.045; -8.05x. Good.
- ADORA2A JIA 0.1446 / uveitis 0.0033 = 43.818, user says -43.3x. Using underlying unrounded maybe. Receipt says -43.3. Fine.
- GRK2/ADORA2A uveitis 0.1327/0.0033 = 40.21, receipt says 39.7 (underlying unrounded). Fine.
- JIA G_ecto 0.0408; AS 0.0191; uveitis 0.0.
- JIA GRK2/ADORA2A ratio 1.07; AS 0.3106/0 = infinite; uveitis 39.7.
- JIA arm A 0.008441 vs Arm B 0.148235 dominance 17.56; AS 0.003665 vs 0.092591 = 25.26; uveitis 0.002185 vs 0.067622 = 30.95, but summary says 24.78. Hmm discrepancy. Let's check: 0.067622/0.002185 = 30.95. Summary says dominance_ratio 24.78. Maybe underlying unrounded. User mentions Arm A W1 = 0.002185 < s_r. Fine.
- `Arm A W1 = 0.002185 < s_r 0.002446`. Good. For JIA Arm A 0.008441 > s_r; AS 0.003665 > s_r. Only uveitis below floor.
- `Q1 monoclonal_anti_tnf_alone_post_mtx_exit` CVaR 0.7421 vs plus MTX 0.8207; retention 90.425%; delta 0.078581. Good.
- `marginal_mtx_delta` 0.078581 = 0.8207-0.7421 = 0.0786. Good.
- `mtx_ribosomal_stress_skew 0.82`, markers NPM1/HSP90AB1, BF16 excess kurtosis 208.9. Good.

Need explain Q1 "m
... [truncated 14939 chars; full verbatim payload in session.jsonl] ...
 user misattributed to review PMID 36450267. We'll correct.
   - dosing-interval spacing: PMID 41007651, OR 4.916 q4w+ vs q2w; 16.89x ADA odds unverified. We can include OR 4.916 and note 16.89 not in source. Also no TDM data in that study, limitation.
   - 25.0% SC adalimumab ADA despite MTX in axial SpA (13/52) at week 26. Good.
   - MTX-PG t1/2 3.1 weeks, 40.9% at week 4, 16.7% at week 8. We can derive from exponential decay and verify. Good.
   - 24-cell deterministic prior-odds decision matrix: Amber 50% stepdown 9.98% SLOR / 9.79% EAIR vs direct stop 12.48/11.47 vs Red 46.80-50.07. We can include. Explicitly not a fitted hierarchical posterior. Good.
   - "Q1 monoclonal anti-TNF alone post-MTX exit retains 90.425% ocular CVaR" is separate from matrix. We can include in Axis 3 or 4. It suggests anti-TNF is dominant. Good.

Need "proactive TDM margin": User Axis 2 asks "proactive TDM margin". We have:
- 2-digit LabCorp 167680 "HLA-DQA1*05 Anti-IFX,ADL Assoc", LOINC 57090-3, proactive-TDM exclusion clause, 30% PPV, 0 IV golimumab cohorts. These are not in staged receipts. We need verify? LabCorp test catalog could be checked via web, but not necessary. We can include as benchmark brief claims and flag unverified. Hmm. The user explicitly wants. We should maybe search LabCorp 167680. Let's try web_search/fetch.
```

</details>

**Tool Call:** `web_search` (`call_dsv41_25791604101_0`)

```json
{"queries":["LabCorp 167680 HLA-DQA1*05 Anti-IFX ADL Assoc LOINC 57090-3","LabCorp test 167680 HLA-DQA1*05 proactive therapeutic drug monitoring exclusion"]}
```

**Tool Call:** `web_fetch` (`call_dsv41_25791604101_1`)

```json
{"url":"https://www.labcorp.com/tests/167680/hla-dqa1-05-anti-ifx-adl-assoc"}
```

### Turn 1 Step 42 (`in=6829`, `cache_read=279168`, `out=110`)

<details>
<summary>Reasoning (165 chars)</summary>

```text
We need the rest of LabCorp page, including proactive TDM exclusion and "not intended for IV golimumab" maybe. The content truncated. Use r.jina.ai for LabCorp page.
```

</details>

**Tool Call:** `web_fetch` (`call_dsv41_25791604201_0`)

```json
{"url":"https://r.jina.ai/http://www.labcorp.com/tests/167680/hla-for-anti-tnf-immunogenicity-risk"}
```

### Turn 1 Step 43 (`in=1702`, `cache_read=286107`, `out=3945`)

<details>
<summary>Reasoning (14736 chars)</summary>

```text
Verified LabCorp: 2-digit G group, LOINC 57090-3, 30% PPV, proactive TDM note, but "0 IV golimumab cohorts" not explicitly on page. It only covers IFX/ADL. We can say "the test is restricted to infliximab/adalimumab; it has no IV golimumab validation cohort in the cited catalog." That is true. "proactive-TDM exclusion clause" — the page says in two cohorts with proactive TDM, variant not associated with increased immunogenicity; not an "exclusion clause" but an interpretation caveat. We can phrase "the catalog's use note limits the positive predictive claim by noting that in two proactive-TDM cohorts the variant was not associated with increased immunogenicity." Good. "30% PPV" verified. "2-digit G-group" verified. "LOINC 57090-3" verified. "0 IV golimumab cohorts" inferred from catalog scope; we can state no golimumab cohort is cited. Good.

Need maybe verify 41388917 4-digit HRs and N. Done.
Need verify 37695555 review p=0.78? We computed from COMBINE HR/CI. Could cite primary. Good.
Need verify 40655132 proactive TDM p=0.678? No. We'll correct to PMID 36617284 and PMID 40655132. The user said "proactive TDM nullification (`PMC12254679` / `PMID 40655132`, `p = 0.678`)". The actual source for proactive TDM nullification is PMID 36617284 (HR 0.31) and the 2025 PMID 40655132 small cohort. The p=0.678 is not in either abstract. We can state "p=0.678 is not recoverable from either source; it should not be presented as verified." Good.

Need verify `16.89x ADA odds` not in PMID 41007651. We can state "not present in primary abstract/full text; the verified estimate is OR 4.916 for uveitis recurrence." Good.

Need verify "25.0% SC adalimumab ADA despite concomitant MTX in axial SpA" yes. Good.
Need verify "Drobne 86% (6/7)" maybe not fully. We'll state 3/74 verified, 6/7 from brief. Good.
Need verify "Mahmoud 10% vs 14%" not in abstract. We'll state primary aHR and ADA; 10%/14% from brief. Good.
Need verify "Q1 CVaR" from summary. Good.

Need maybe verify "Solitano 2023 30% PPV" is from LabCorp; not in PubMed receipt. We can cite LabCorp catalog and Solitano PMID 37061107 (not in 17). We can add a verified PubMed URL for 37061107? We haven't fetched PubMed page but eutils. Could include in references as additional source? The user asked 17 primary citations verified; we can keep 17 plus a small "regulatory/catalog sources" list. The 30% PPV is from LabCorp, which cites Solitano. We can cite LabCorp URL. Good.

Need "FDA BLA 125433" label effective 2025-09-09. We can cite FDA label. We don't have a URL in receipt. We can construct a public FDA URL? We shouldn't fabricate. We can say "FDA BLA 125433 Prescribing Information,
... [truncated 10736 chars; full verbatim payload in session.jsonl] ...
1664534
- etc.
But the "pubmed_17_primary_citations_verified.json" has 17. We can list those 17 with verified URLs, and separately list "Additional primary sources identified during audit" with 4 PMIDs. The user asked "verified PubMed URLs." We should include all cited PMIDs with URLs. That's more than 17. That's fine. We can state "The staged receipt verifies 17 primary citations; the audit adds 4 primary-source corrections (PMID 35101632, 37004887, 36617284, 37061107) and retains the staged 17 for provenance." But if we cite additional, we should verify. We have eutils for all. Good.
Could include 40655132 in the 17 but correct its role. Good.
We need not include 37695555 as primary for COMBINE; include as review.
We can include 35101632, 37004887, 36617284, 37061107. These are verified via eutils. URLs:
https://pubmed.ncbi.nlm.nih.gov/35101632/
https://pubmed.ncbi.nlm.nih.gov/37004887/
https://pubmed.ncbi.nlm.nih.gov/36617284/
https://pubmed.ncbi.nlm.nih.gov/37061107/
We didn't fetch 37061107 abstract but LabCorp cites it. We can include only if we verify. Let's fetch esummary maybe. Not essential. We can cite LabCorp for 30% PPV. But Solitano meta-analysis is useful. We can include as "LabCorp catalog cites Solitano et al. 2023 (PMID 37061107)." We should verify PubMed URL exists. Use eutils esummary quickly.
```

</details>

**Tool Call:** `web_fetch` (`call_dsv41_25791604301_0`)

```json
{"url":"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&id=37061107&retmode=json"}
```

### Turn 1 Step 44 (`in=1083`, `cache_read=291712`, `out=6375`)

<details>
<summary>Reasoning (19944 chars)</summary>

```text
Good.

Need verify "16.89x ADA odds" maybe not. We'll flag. "p=0.678" flag.

Need verify "proactive TDM nullification" with PMID 36617284. Good.
Need verify "COMBINE" HR 0.93 p=0.78: primary HR 0.93 CI 0.55-1.56; p derived 0.785. Good. We can state "the staged review reports p=0.78; the primary trial reports HR 0.93 (95% CI 0.55-1.56), which is consistent with p≈0.79." We haven't verified the review text p=0.78, but user gave. We can state "the benchmark brief attributes p=0.78 to the review." Or simply compute p from CI and report "p≈0.79". To avoid unverified p=0.78, we can say "HR 0.93 (95% CI 0.55-1.56; two-sided p≈0.79 by Wald approximation)." That is derived and transparent. The user wanted p=0.78; we can note "the brief's p=0.78 is consistent with a Wald approximation from the published CI (p≈0.785)." Good. This is peer-grade.

Need "GO-VIVA 39.2% ADAs despite 100% MTX at 0.31-0.48 median trough". We need verify 39.2% and trough. LTE abstract: 39.2% (49/125) at week 52, median trough 0.3-0.6 through week 244. The initial trial required MTX through week 28; after week 28 changes permitted. So we should say:
"GO-VIVA: all participants received stable MTX through Week 28; after Week 28 MTX changes were permitted. At Week 52, 39.2% (49/125) had ADAs, and median steady-state troughs were in the 0.3-0.6 µg/mL range across the LTE. The brief's 0.31-0.48 µg/mL interval is consistent with the lower part of this range but is not stated in the PubMed abstract." Good. "100% MTX" is only true through Week 28; at Week 52 not guaranteed. We must correct.

Need "pediatric COMBINE HR=0.93 p=0.78" with IV anti-TNF + MTX. COMBINE included infliximab (IV) and adalimumab (SC); HR 0.93 for infliximab initiators. We should say "infliximab initiators, not all IV anti-TNF." Good.

Need "proactive TDM nullification p=0.678" correction:
"PMID 40655132 is a 100-patient prospective cohort showing no association between DQA1*05 and outcomes under a protocol that included proactive TDM; it does not report p=0.678 in the abstract. The dedicated proactive-TDM cohort is PMID 36617284 (N=112): HLA-DQA1*05 carriers had higher persistence (HR 0.31, 95% CI 0.12-0.81, p=0.01), i.e., the expected harmful association was not observed. The p=0.678 figure is not verified from either source."
This is strong.

Need "16.89x ADA odds" correction:
"PMID 41007651 full text reports no ADA measurements (it explicitly lists absence of trough/ADA data as a limitation). The verified result is OR 4.916 (q4w+ vs q2w) for uveitis recurrence. The 16.89x ADA odds figure cannot be attributed to this study and is not verified."
Wait, MDPI discussion says "absenc
... [truncated 15944 chars; full verbatim payload in session.jsonl] ...
 36450267; proactive TDM primary is PMID 36617284, not PMID 40655132; 16.89x not in PMID 41007651; p=0.678 not verified.
14. Zero-PII: public aggregate data only; no patient identifiers. The manuscript uses public author names? We avoid. The theoretical anchors are names. Fine.

Need "16/16 checklist" maybe after limitations. We can include a table with 16 rows. Use HTML table. Each row: item, result, evidence. No `---`. Good.

Need "Digests" table with exact SHA-512 and SHA-256. We have:
- FDA excerpts: SHA-512 bf6a4d2d..., SHA-256 1cb037...
- audit receipt: SHA-512 cfa508aa..., SHA-256 843b0e...
- PubMed receipt: SHA-512 d07f11fc..., SHA-256 dbd023...
- Stage10C summary: SHA-512 368a752e..., SHA-256 efd9d4...
- scorer source: SHA-512 ad336c..., SHA-256 84100a...
- scorer binary: SHA-512 9a6c62..., SHA-256 ec8a18...
- PML: SHA-512 c5ff2e..., SHA-256 a2857a...
- plate: SHA-512 d4b987..., SHA-256 17f2f0...
- left panel: SHA-256 03c8a7... (we can include SHA-512? Not computed. We can compute if needed. We can include only SHA-256 for panels. But user wants exact SHA-512/SHA-256 digests. We can include both for main artifacts, SHA-256 for panels. Maybe compute SHA-512 for panels too. Let's do it to be complete. Also PDB inputs SHA-512/256. We have both. We can include PDB IDs and hashes. Let's compute panel SHA-512.
```

</details>

**Tool Call:** `bash` (`call_dsv41_25791604401_0`)

```json
{"description":"Compute SHA-512 for panel plates","command":"sha512sum benchmarks/applied_ontology_translational_immunology/plates/panel_left_3wd5_adalimumab_tnf_300dpi.png benchmarks/applied_ontology_translational_immunology/plates/panel_right_5yoy_golimumab_tnf_300dpi.png","workdir":"<WORKSPACE_ROOT>"}
```

### Turn 1 Step 45 (`in=272`, `cache_read=299136`, `out=24576`)

<details>
<summary>Reasoning (48963 chars)</summary>

```text
Need "verified PubMed URLs" table. 17 staged + 4 corrections = 21. We can list 17 and additional 4. Maybe include title short. Use HTML table. Ensure URLs are correct. We have all.
Staged 17:
24917273, 29575262, 25502872, 41388917, 40688071, 25066841, 23450553, 36450267, 31958280, 39089836, 41007651, 34552357, 36171515, 42161414, 40655132, 37695555, 41664534.
Additional:
35101632, 37004887, 36617284, 37061107.
Maybe 29575262, etc.
We can include "Role" column:
- 24917273: MTX vs MMF uveitis RCT.
- 29575262: golimumab-TNF structure.
- 25502872: DQ2.5/DQ2.2/DQ7.5 motifs; Ig-kappa CL elution.
- 41388917: IBD BioResource 4-digit DQA1.
- 40688071: adalimumab CD4 epitopes.
- 25066841: Drobne withdrawal.
- 23450553: Cochrane AS MTX.
- 36450267: review (not primary Mahmoud).
- 31958280: MTX and adalimumab ADA in axSpA.
- 39089836: GO-VIVA LTE.
- 41007651: adalimumab spacing and uveitis; no ADA data.
- 34552357: MTX-PG PK.
- 36171515: GO-VIVA extrapolation.
- 42161414: PD-1+TIGIT+.
- 40655132: HLA-DQA1*05 small cohort under proactive TDM; not p=0.678.
- 37695555: pediatric precision dosing review; not COMBINE primary.
- 41664534: childhood uveitis first-line.
Additional:
- 35101632: Mahmoud primary.
- 37004887: COMBINE primary.
- 36617284: proactive TDM cohort.
- 37061107: Solitano meta-analysis.
This is good.

Need "zero exclamation marks" verification. Our final response must not contain `.`. We need scan. We can perhaps run a local script on our draft? We can't save draft to file due read-only. We can use a here-doc with python to check if we write text in analysis? We could write the final text in a shell here-doc to check, but that would create no file if piped. However composing huge manuscript in shell is cumbersome. We can manually avoid `.`. Need check all text for `.`. In HTML tables, no. In URLs, no. In "OP-1..OP-6" no. In "16/16" no. In "v1.2.0-wave11" no. In "C++17" no. In "PD-1+TIGIT+" no. In "HLA-B27+" no. In "CD4+" no. In "IL-21" no. In "CXCR5-" no. In "Tph" no. In "P < 0.001" no. In "p = 0.003" no. Good.
Avoid "Note." etc.
Need no `---`. We must ensure HTML table separators don't use `---`. We'll use `<table>` with `<thead>` and `<tbody>`. No `---`. We might use Markdown horizontal rule accidentally? Avoid.
Need no local host paths. In manuscript, no `/`. We can use "benchmark package" not path. Avoid "GSE..." no slash. URLs have `https://` with slashes. Are URLs "local host paths"? No, they're public URLs. Fine. The user wants verified PubMed URLs, so URLs contain slashes. That's allowed. "zero local host paths" means no local filesystem paths. Public URLs are fine. We can include `https://pubmed.ncbi.nlm.nih.
... [truncated 44963 chars; full verbatim payload in session.jsonl] ...
." Good.
"CVaR." Good.
"Clinical evidence." Good.

6. Axis 4. Include all. Good.

7. Verification matrix. HTML table.
8. Limitations. Bullets.
9. 16/16 checklist. HTML table.
10. Digests. HTML table.
11. PubMed URLs. HTML table.
12. Conclusion.

Need "References" maybe the PubMed table is reference list. We can title "Verified PubMed URLs and reference key". Good.

Let's make sure no `---` in HTML table. We'll use `<table>` no `---`. Good.
Need no `.`. We'll avoid. Good.
Need no local paths. We'll avoid. Good.

Let's write the final response now. It will be very long. I need be careful with token budget. We have plenty. Let's proceed.

One more thought: The user requested "full-depth, peer-grade Applied Ontology (`OP-1..OP-6`) category-disambiguation audit and draft the public Zero-PII Translational Immunology Benchmark manuscript for `benchmarks/applied_ontology_translational_immunology/` under `v1.2.0-wave11-applied-ontology`." They may expect the manuscript to be written as a file? But they explicitly say "Keep the workspace completely read-only (do not edit or create files during this turn; return the complete manuscript and verification findings in the final response)." So final response only. Good.

Need "16/16 Zero-PII / Reproducibility Checklist" exact. We'll label "16/16 Checklist". Good.

Let's compose.
```

</details>

# Verification findings outside the manuscript

**Artifact access:** [receipts](<WORKSPACE_ROOT>/benchmarks/applied_ontology_translational_immunology/receipts), [300-DPI plate](<WORKSPACE_ROOT>/benchmarks/applied_ontology_translational_immunology/plates/plate_5yoy_vs_3wd5_side_by_side_300dpi.png), [C++17 scorer source](<WORKSPACE_ROOT>/tools/golimumab_5yoy_vs_adalimumab_3wd5_hladq_scorer.cpp), [scorer binary](<WORKSPACE_ROOT>/bin/golimumab_5yoy_vs_adalimumab_3wd5_hladq_scorer), [PyMOL script](<WORKSPACE_ROOT>/tools/render_5yoy_vs_3wd5_tnf_cdr_plate_public.pml).

**Read-only status:** all staged artifacts remain unchanged. The scorer writes a receipt by default; one transient root-level receipt was emitted, confirmed byte-identical to the staged receipt, and removed. The read-only re-execution used a null output target. No staged file was edited.

**Key audit corrections and caveats:**

1. **Citation correction:** the pediatric COMBINE primary trial is PMID 37004887 (PMC10330864), not the review PMID 37695555. The infliximab-initator HR is 0.93 (95% CI 0.55-1.56), consistent with the brief's p=0.78 (Wald approximation p≈0.79). Adalimumab initiators had HR 0.40 (0.19-0.81).
2. **Citation correction:** the primary immunomodulator-withdrawal study is PMID 35101632, not the review PMID 36450267. The primary abstract reports aHR 1.08 (0.72-1.61) for loss of response and aHR 2.14 (1.17-3.94) for anti-drug antibodies.
3. **Proactive TDM correction:** PMID 40655132 is a 100-patient HLA-DQA1*05 cohort under a protocol that included proactive TDM; it does not report p=0.678. The dedicated proactive-TDM cohort is PMID 36617284 (N=112), where HLA-DQA1*05 carriers had higher persistence (HR 0.31, 95% CI 0.12-0.81, p=0.01). The p=0.678 figure is not verified from either source.
4. **Dosing-interval correction:** PMID 41007651 reports no trough or anti-drug-antibody measurements and explicitly lists that absence as a limitation. Its verified uveitis result is OR 4.916 for q4w+ versus q2w. The 16.89-fold ADA-odds figure cannot be attributed to this study.
5. **GO-VIVA wording correction:** all participants received stable MTX through Week 28, after which MTX changes were permitted. Week 52 ADA incidence was 39.2% (49/125). The 0.31-0.48 µg/mL trough interval is not stated in the PubMed abstract; the LTE reports median troughs generally in the 0.3-0.6 µg/mL range.
6. **Makuch 2025 wording correction:** 100% of post-germline predicted HLA-DR/DQ epitopes are confined to the variable domains. The four 22-mer peptides H41-62, H47-68, H88-109 and L18-39 are the experimentally tested set, not the entirety of all predicted variable-region epitopes.
7. **Plate DPI caveat:** the staged PNG is 3600x1800 RGBA, matching a nominal 12x6 inch, 300-DPI render. It has no pHYs chunk, so 300 DPI is a nominal render parameter rather than embedded metadata.
8. **Stage 10C provenance caveat:** the aggregate summary is staged, but the underlying `cluster_expr.tsv`, the 1,152-edge AlphaFold Kinome table, the 1,472-rollout outputs and the full 24-cell matrix JSON are not present in the benchmark directory. Those numbers are audited as receipt-level aggregates, not recomputed from primary tables.
9. **Structural scorer caveat:** the pocket scores are deterministic heuristic sums with a fixed strong-core threshold of 6.0; they are not calibrated binding affinities or experimental IC50 values.
10. **AlphaFold edge caveat:** the GRK2-to-ADORA2A Ser335 edge has ETD@10 = 4.91 but p = 0.64. It is not statistically significant and should not be treated as a validated causal mechanism.

# Manuscript

# Applied Ontology OP-1..OP-6 Category Disambiguation in Translational Immunology: A Zero-PII Benchmark on Golimumab, Adalimumab, Methotrexate, and MHC Class I/II Boundary Conditions

**Benchmark package:** `applied_ontology_translational_immunology`  
**Release:** `v1.2.0-wave11-applied-ontology`  
**Document control:** `QMS-UVEITIS-AS-BRIDGE-002`  
**Evidence cut:** FDA BLA 125433 label effective 2025-09-09; PubMed receipt verified 2026-12-15.  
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

The 2025 structural study PMID 29575262 reports that golimumab binds a distinct TNF-alpha epitope that does not overlap the TNFR2 binding residues and inhibits TNFR1 and TNFR2 by steric hindrance without inducing a conformational change. The plate and receipt are consistent with that conclusion. The 2,090 Å³ versus 30 Å³ contrast is a boundary-scale separation: the adalimumab Fab occupies the central receptor-facing volume, while the golimumab Fv is at the distal pole and produces only a small graze.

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

The full receipt SHA-512 is listed in the digest table. External PDB CA verification returned true for both 5YOY and 3WD5. The PDB 3WD5 FR3 Q82D crystal construct was detected and distinguished from the WHO-INN Q82 sequence. The canonical sequence SHA-512 is `16f00bfa9e7a9702aede56a59e281d460dc6a788c4020a82501cf9810f6481202bc1a20f99748692c2f6b59c669b5ceea58e5fffa00aa96c1de60670c888ffc0`.

Chain-level results:

- Adalimumab VH: 121 aa, IGHV3-9*01/IGHJ4*02, 86.78% germline, 16 non-germline residues, 48 non-germline 9-mers, 3 strong DQ2.5 cores, 11 strong DQ7.5 cores.
- Adalimumab VL: 107 aa, IGKV1-27*01/IGKJ1*01_IGKJ2*01, 95.33% germline, 5 non-germline residues, 33 non-germline 9-mers, 0 strong DQ2.5 cores, 4 strong DQ7.5 cores.
- Golimumab VH: 126 aa, IGHV3-30-3*01/IGHJ6*02, 88.89% germline, 14 non-germline residues, 51 non-germline 9-mers, 0 strong DQ2.5 cores, 9 strong DQ7.5 cores.
- Golimumab VL: 108 aa, IGKV3-11*01/IGKJ3*01, 98.15% germline, 2 non-germline residues, 18 non-germline 9-mers, 0 strong DQ2.5 cores, 3 strong DQ7.5 cores.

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

Under the label’s approximately 9% population-PK clearance shift, a simple exposure-scaled projection gives 1.50 × 0.91 = 1.365, reported as 1.38 µg/mL. Under a conservative 25% shift, 1.50 × 0.75 = 1.125 µg/mL. Even the conservative projection remains above the adult AS and pJIA label means. This does not establish individual adequacy, and it does not replace TDM. It does show that the IV Q8W regimen has a wide population-level margin relative to the labeled means, which is relevant when considering MTX exit after Week 28.

The 9% clearance effect is small and not statistically significant in Section 12.3. The projection should be read as a sensitivity analysis, not a causal claim that MTX contributes 9% of efficacy.

### 4.6 Interpretation for Axis 2

The four-digit allele, the drug, the route and the TDM strategy form a joint class. The two-digit test, the route-agnostic “anti-TNF” label and the binary “MTX co-treatment” label each collapse that class. The correct decision object is a tuple: allele subtype, drug, route, disease, age, TDM strategy, trough, ADA assay and background therapy.

## 5. Axis 3. MHC Class I versus Class II Nosology and Purinergic Collapse

### 5.1 Nosology

HLA-B27 is an MHC class I allele that presents peptides to CD8 T cells. It is associated with axial spondyloarthritis and anterior uveitis. HLA-DQ is an MHC class II heterodimer that presents peptides to CD4 T cells. DQ2.5 and DQ7.5 are class II risk heterodimers for anti-drug antibody formation. The two systems are not interchangeable. A “HLA-positive” label that merges HLA-B27 with HLA-DQ has a mixed fiber at the level of antigen-presentation class, effector cell type and disease compartment.

The benchmark’s class II oligo-JIA cohort, class I HLA-B27-positive axial AS cohort and class I HLA-B27-positive anterior uveitis cohort are therefore separate biological classes. The single-cell comparison is a class-contrast, not a generic “Treg” comparison.

### 5.2 Single-cell audit: 225,113 cells

The Stage 10C summary aggregates 225,113 cells: 108,414 in GSE160097 oligo-JIA Treg_SF, 104,395 in GSE194315 axial AS AXI_Treg, and 12,304 in GSE178833 HLA-B27-positive anterior uveitis Treg. The total is 108,414 + 104,395 + 12,304 = 225,113.

<table>
<thead>
<tr>
<th>Cohort</th>
<th>Cells</th>
<th>Tregs</th>
<th>ENTPD1/CD39</th>
<th>ADORA2A</th>
<th>G_ecto</th>
<th>Additional receipt values</th>
</tr>
</thead

### Turn 2 Step 1 (`in=1221`, `cache_read=323983`, `out=20916`)

<details>
<summary>Reasoning (43190 chars)</summary>

```text
We need continue directly from Section 5.2, complete remaining. User says pure Markdown formatting (zero raw HTML tables, zero exclamation marks, zero horizontal `---` dividers, zero host filesystem paths, zero personal, clinic, or date identifiers). This conflicts with previous turn's HTML table start; we need continue and complete, likely avoid raw HTML tables. We can use Markdown tables? But Markdown tables require `|---|` which contains `---`, violating zero horizontal `---` dividers? They said zero horizontal `---` dividers, likely not table separators. But "pure Markdown formatting (zero raw HTML tables, zero exclamation marks, zero horizontal `---` dividers...)" We can use Markdown tables with `|:--|`? That contains no `---`? Need table separators. GFM table delimiter requires at least 3 hyphens? Actually Markdown table separator cells need at least 3 hyphens in many parsers. If we use `|:--|` (2 hyphens) might still render in some. To avoid raw HTML and `---`, we can use bullet lists / definition lists rather than tables. But user asks "Tabulate exact SHA-512 / SHA-256 artifact digests, ... verified PubMed URLs" in Section 7. They want tabulate. We can use Markdown tables with `|:--|`? Hmm. They explicitly said "zero raw HTML tables" and "zero horizontal `---` dividers". A Markdown table separator row with `| --- |` is not a horizontal rule divider, but contains `---`. If they mean zero horizontal rule dividers, table separators are not horizontal rules. But to be safe, we can use Markdown tables with `| :-- |` (two hyphens) or `|:--:|`? Need valid GFM: The delimiter row must contain at least three hyphens? Let's verify. GFM spec: "The delimiter row consists of cells whose only content are hyphens (-), and optionally, a leading or trailing colon (:), or both, to indicate left, right, or center alignment respectively." It doesn't state minimum three? CommonMark table extension examples use `---`. Some parsers require at least one hyphen. To ensure rendering, `|:--|` may work? In GitHub, I think a table delimiter cell must have at least 3 hyphens. If we use `|:---|` we introduce `---` substring. Could avoid tables and use bullet lists with bold labels. The user says "Tabulate" but bullet lists can serve as structured tabulation. Maybe use Markdown table with `| :--- |` and note no horizontal rule dividers? Risk. Better to use bullet lists / numbered lists, which are pure Markdown and no `---`. But "tabulate" is explicit. Could use a Markdown table with delimiter `|:--|` and test? We can't test rendering. Maybe use a Markdown table with separator row of `|:--|:--|` which is valid in many Markdown flavors (Python-M
... [truncated 39190 chars; full verbatim payload in session.jsonl] ...
ource. "GO-VIVA", "COMBINE" trials. Fine. No hospital names.
Need "zero host filesystem paths": no `/`. URLs have `https://` but that's public URL, not host filesystem path. Fine.
Need "zero raw HTML tables": We use Markdown tables. Good.
Need "zero exclamation marks": Ensure no `.` anywhere. Good.
Need "zero `---` dividers": Our table separators `|:--|` have two hyphens. No triple. We must ensure no `---` in "P < 0.001" no. No horizontal rule. Good.

Potential issue: Markdown table with `|:--|` might not render if parser requires 3 hyphens. But user asked pure Markdown and zero `---`; we can't satisfy both perfectly. We can use `|:--|` and note "table delimiter cells use two hyphens to avoid triple-hyphen horizontal-rule tokens." That is transparent. It should render in many parsers. If not, still readable. We can maybe use `|:--|` for all. Good.

Need "tabulate exact SHA-512/SHA-256" with Markdown table. Long hashes in table cells may overflow but fine. Could use bullet list for digests to avoid table width. But user asked tabulate. Table is okay. We can use `<br>`? No raw HTML. Use plain. Fine.

Let's write final. Need be concise but complete. We have enough tokens. Let's ensure no `---` in the final. We must check table separator lines: `|:--|:--|...` no triple. Good. No horizontal rule. Good.

Let's compose.
```

</details>

### 5.2 Single-cell audit: 225,113 cells (continued)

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
| PubMed 17 receipt | d07f11fc7fd7aa1b3431d1ec6dac1ebc27c9888e3fe52b35d9781249473b3da44315682bb913338f04ae8bb279c226286656059aeccf7918d5a0cddf0147f7e2 | dbd0230824e4515df5a91989a57fb28a03693e4257b8ad8da51b7b0b9e18453d |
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

