# Genotype formats and encodings in d2d

## Reading genotypes (intake)

| Format | How intake recognises it | What it becomes |
|---|---|---|
| VCF, HapMap | file extension (one file; several VCFs go to the agent) | 0/1/2 dosages |
| Wide 0/1/2 or -1/0/1 matrix | most cells in that set | 0/1/2 dosages |
| Wide genotype letters (A/B/H, B/D, AA/AG/GG; R/qtl2, MapMaker) | `matrix_letters` | per marker the commonest allele is 0, the other 2, H or a mixed pair 1 |
| Wide polyploid dosage (0..k, k <= 8, with 0 present) | `matrix_dosage`; the agent confirms the ploidy | dosage kept 0..ploidy (encoders standardise each marker) |
| Wide founder or allele codes (1-8, or any <= 16 whole-number categories without 0) | `matrix_categorical` | one 0/2 column per marker x category |
| Long table (line, marker, value), dosage or category | `long_012`, `long_categorical` (needs a line and a marker column) | as above |
| Genotypes split over several files (per chromosome, per sample) | two same-shaped genotype tables, or several VCFs: the agent writes an adapter | as the adapter returns |
| Anything else (PLINK, founder probabilities, a lab's own format) | the file appears in `unrecognised_files`; the intake agent writes an **adapter** | dosage (0..ploidy), one-hot categories, or 2 x founder probability per column |

Every table reader skips leading `#` comment lines. Marker x line files may carry chromosome and
position columns beside the lines (`chr`, `chrom`, `pos`, `bp`): they become the marker map, not lines.
Numeric line IDs (mice numbered 1, 4, 5) and ID columns read as decimals because of gaps (6932.0) match
their lines. A dataset with no recognised genotype file but a wide or unreadable table goes to the agent
rather than being treated as images-only.

### Adapters

The intake agent writes `load(source) -> {lines, markers, values, kind, ...}` (contract at the top of
`d2d/genotype_adapters.py`) plus at least five spot checks read straight from the raw file. d2d then:

1. refuses code that imports anything but reading libraries, writes files, starts processes or uses eval;
2. runs it in its own process (time limit, no API keys in its environment), reading the source folder;
3. verifies shape, unique IDs, value ranges, probabilities summing to 1, missingness, the spot checks, and
   agreement with the dataset's kinship matrix when one ships (IDs matched across suffixes such as `_TC`);
4. on a failed check stops intake with the report (`dataset/<name>/adapter/verification.json`), so the
   agent can fix the adapter.

Tested 2026-11-29 on MexMAGIC founder probabilities (`test_founder_probs`): all checks passed, kinship
agreement r 0.23 on 3,000 genes. A wrong spot check and a row-scrambled adapter (kinship r 0.01) both failed.

## Format test suite (2026-12-01)

Public genotype datasets in their native formats (`code/session_scripts/build_genotype_suite.py`,
`build_gloroots_source.py`; sources under `E:/D2D/d2d_sources/gsuite_*`). The genotype-only sets get a
flat grey placeholder image per line, so they test intake and genetics only. CV r is the ridge
cross-validation of the dataset's own phenotypes from all markers (mean over traits).

| Dataset | Format | How it was read | Lines x markers | CV r |
|---|---|---|---|---|
| Maize MAGIC (qtl2data) | R/qtl2 letters A/B, markers as rows, `#` comments | rules (`matrix_letters`) | 529 x 41,324 | 0.39 |
| Arabidopsis MAGIC, 19 founders | R/qtl2 letters A/B/H | rules | 703 x 1,251 | 0.33 |
| Diversity Outbred mice | R/qtl2 letters A/H/B, heterozygous, numeric IDs | rules | 261 x 6,394 | 0.15 |
| BXD mice | letters B/D | rules | 198 x 7,320 | 0.42 |
| Collaborative Cross | letters, 20 per-chromosome files, IDs with "/" | agent adapter (6/6 spot checks) | 69 x 110,054 | no traits |
| Tetraploid potato (GWASpoly) | dosage 0-4 with chrom/bp columns | rules, agent confirmed ploidy | 958 x 9,888 | 0.38 |
| GLO-Roots Arabidopsis + 1001 Genomes | 85 single-sample VCFs listing only non-reference sites | agent adapter (8/8 spot checks) | 85 x 1,719,901 | 0.26 (root length) |

Before the fixes, intake treated the four R/qtl2 sets as images-only (their `#` comment lines made every
table unreadable, and letters were not a genotype format) and took the potato phenotype table for the
genotypes. Not tested yet: R data files (BGLR wheat DArT 0/1, adegenet microsatellites, influenza SNPs) and
the 1001 Genomes HDF5 matrix, which need the `rdata` and `h5py` packages.

## Choosing the encoding (genetics)

Menu: `pca`, `windows`, `hybrid`, `qtl_only`. Settings come from the data:

- **Window size:** about 4 x the marker distance where median LD r^2 falls below 0.1, 50-500 markers
  (RIL v5: r^2 still 0.59 at 100 markers -> 500).
- **PCA variance:** the target cross-validation favours, stepped down when it needs more PCs than half the lines.

Choice:

- **Sparse designs or <= 500 markers:** `qtl_only`.
- **Otherwise:** ridge cross-validation of traits from each encoding's features (a cheap proxy).
- **When the proxy's gap is within 0.10 r, or there are no traits:** the decision's `compare` lists the
  encodings (plus `hybrid` for one-image-per-line datasets of 500+ lines). Training writes one array task
  per size x encoding, and QC keeps the run whose genotype helps most on held-out lines (genotype gain).

Why the band is wide: on the RIL the proxy favoured PCA by 0.05 r, but the trained windows model was clearly better.

### GLO-Roots through the whole pipeline (2026-12-02)

514 soil-grown Arabidopsis root systems (LaRue, Lindner et al. 2022; last time point of each rhizotron) with
1001 Genomes genotypes, run through intake, images, traits, genetics and training (scripts plus a dry run;
QC and analysis need the trained models).

- Traits measured by d2d on every image against the authors' own measurements of the same images:
  total root length r 0.997, root density in the convex hull 0.978, convex hull area 0.889, width 0.78,
  depth 0.72 (a bounding box reaches stray specks).
- Genetics: 1.7 million SNPs in about 3 minutes; trait prediction r 0.2-0.3 from 85 accessions.
- Training: a 4-task array (small and medium, PCA and windows); the windows dry run built 34,401 windows
  plus 32 PCs and passed.

What it exposed, all fixed:

| Stage | Problem | Fix |
|---|---|---|
| intake | several VCFs: the first one alone was read | several VCFs go to the agent for an adapter |
| intake | a line ID column with gaps reads as decimals (6932.0) | whole-number IDs written as integers |
| images | numeric line IDs crashed the contact sheet | every read of the image index, split and metadata keeps line IDs as text |
| images | 290 of 514 root images excluded as blank | blank is judged against the dataset's typical subject size; the subject detector keeps thin, fragmented subjects on a plain background (masks of 10 other datasets unchanged) |
| genetics | pandas ran out of memory on 1.7 million columns | the genotype table is read a line at a time, as the trainer reads it |
| traits | router had no root-system type (guessed X-ray) | `whole root system` type; 11/11 datasets routed correctly |
| traits | measurement kept the largest fragment of the root system | `subject_parts: all` for many thin pieces (switched on automatically when the largest piece holds < 50% of the subject and pieces are < 3.5 px wide), with depth, width, convex area, total length and density |
| training | the trainer read numeric line IDs as integers and fitted the encoder on no lines | the launcher keeps `line` and `genotype` columns as text in the trainer's process (project code unchanged) |

### R data and HDF5, read by fresh agents (2026-12-02)

These went through the real path: a fresh Opus intake agent (no context but its instructions and the
task) read the raw files, wrote an adapter with spot checks, and d2d verified it.

| Dataset | Format | Lines x markers | Spot checks | Notes |
|---|---|---|---|---|
| BGLR wheat (CIMMYT) | `.RData`, DArT 0/1 with no row names | 599 x 1,279 | 7/7 | the agent took line IDs from the phenotype matrix's row order and confirmed it (marker relatedness vs pedigree r 0.25, shuffled 0.00) |
| BGLR heterogeneous-stock mice | `.RData`, 0/1/2 | 1,814 x 10,346 | 7/7 | strong LD, so the genetics agent chose LD-block windows |
| Cats (adegenet `nancycats`) | `.rda` genind, 9 microsatellites | 237 x 108 alleles | 10/10 | allele counts per locus, missing loci -1 |
| Cattle breeds (adegenet `microbov`) | `.rda` genind, 30 microsatellites | 704 x 373 alleles | 7/7 | |
| Influenza H3N2 (adegenet) | `.rda` genind, haploid, 125 sites | 1,903 x 292 one-hot | 7/7 | nucleotide per site as a category |
| GLO-Roots + 1001 Genomes HDF5 | imputed SNP matrix, 10.7M SNPs x 1,135 accessions | 85 x 100,000 | 7/7 | the agent checked relatedness against the shipped kinship file (r 0.92) |

Few markers (microsatellites, the 125 flu sites) lead the rules to `qtl_only`: the allele columns are read
directly, with no compression.

**VCF adapter against the HDF5 matrix.** At the 82,334 SNPs both GLO-Roots sources share, they agree on
92.7% of calls. Every disagreement is a site the VCF adapter read as reference because it was missing from
an accession's file, where the imputed matrix says alternative: 9.7% of those calls. Alternative calls agree
100%, and relatedness from the two sources agrees at r 0.976. The HDF5 source is the more accurate one.

**Gaps found:**
- Traits and covariates stored inside an R file (wheat yields, mouse phenotypes, flu isolation years) are not
  read: intake takes traits only from CSV/TSV/parquet tables. Exporting them to a table works today.
- Six agents run in parallel shared one scratch folder and overwrote each other's draft adapters; one decision
  embedded the wrong adapter. d2d refused it when it ran (the file it read did not exist). `/d2d` runs tasks one
  at a time, which avoids this.
- The decision cache replayed that failed decision, even with `--force-agent`. Fixed: a forced run always asks
  again, a re-asked question ignores the cache until its answer is in, and a decision that fails to apply is
  removed from the cache.
