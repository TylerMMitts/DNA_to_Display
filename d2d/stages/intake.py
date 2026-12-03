# Intake: turn an arbitrary dataset folder into the layout the pipeline reads.
#
# Analysis walks the source folder and reports what is there: images (count,
# formats, folders, filename patterns), tables (columns, a few rows, whether they
# look like a 0/1/2 genotype matrix, a trait table or a file list), VCF and HapMap
# files. It then scores the ways image names could map to genotype IDs by how
# many images each would match.
#
# The decision says which file is which and how an image's line is found. Apply
# writes image_index.csv, genotypes_012.csv.gz + snp_map.csv, traits.csv and the
# train/test split. Images are not copied: the index points at the originals,
# and the image stage writes the training copies.
import gzip
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from ..imaging import IMAGE_EXTENSIONS
from ..project import host_path, write_json
from .base import NOTES, Stage, array, boolean, number, obj, string

# Covariates: columns of a per-line table that describe how or when a line was imaged
# rather than its genotype. Batch effects hide in them (the mouse X-rays changed with
# imaging month), so they are added to the genotype table as one-hot columns: the
# model can then separate them from the genotype, and the results can show how much
# accuracy they explain. Columns that are IDs (colony, litter) are never covariates.
COVARIATE_HINT = re.compile(r'sex|gender|batch|date|plate|site|year|season|rep(licate)?$|block|experiment|'
                            r'operator|location|env|trial|cohort|tray|camera|scanner|run|machine|setup', re.I)
IMAGING_DATE_HINT = re.compile(r'experiment|imag|scan|acqui|photo|captur|measur|phenotyp|assay|session', re.I)
ID_LIKE = re.compile(r'(^|[_\- ])(id|ids|key|uuid|hash)$|^id[_\- ]', re.I)
NUMERIC_COVARIATE = re.compile(r'^(age|dose|days?|weeks?|batch|plate|rep|block|year)([_\- ]|$)|[_\- ](age|dose)$', re.I)
# Bookkeeping counts in a trait table (how many plots or images a mean came from), not traits.
COUNT_COLUMN = re.compile(r'^(n|num|count|number)[_\- ]?(plots?|images?|reps?|replicates?|obs|observations|samples?)$', re.I)
MAX_LEVELS = 200
MIN_GROUP_FOR_TEST = 4          # repeated-genotype designs: smaller groups stay wholly in training
TABLE_EXTENSIONS = {'.csv', '.tsv', '.txt', '.parquet'}
SPLIT_RE = re.compile(r'[_\-. ]+')
ID_HINTS = ('line', 'genotype', 'taxa', 'taxon', 'sample', 'id', 'name', 'accession', 'strain', 'mouse')


def _stem(s):
    return Path(s).stem if isinstance(s, str) else ''


def _fname(s):
    return Path(s).name if isinstance(s, str) else ''


def _rel(path, base):
    return str(Path(path).relative_to(base)).replace('\\', '/')


def _read_table(path, nrows=None):
    path = Path(path)
    if path.suffix == '.parquet':
        df = pd.read_parquet(path)
        return df.head(nrows) if nrows else df
    opener = gzip.open if path.suffix == '.gz' else open
    skip = 0                                # leading comment lines (R/qtl2 files start with '# ...')
    with opener(path, 'rt', errors='replace') as f:
        head = f.readline()
        while head.startswith('#') and skip < 1000:
            skip += 1
            head = f.readline()
    sep = '\t' if head.count('\t') > head.count(',') else ','
    return pd.read_csv(path, sep=sep, nrows=nrows, low_memory=False, skiprows=skip)


def _is_text(col):
    return pd.api.types.is_string_dtype(col) or pd.api.types.is_object_dtype(col)


def _id_str(col):
    """IDs as text. A numeric ID column with gaps is read as floats, and 6932.0 would never match
    the line 6932: whole numbers are written without the decimal part."""
    if pd.api.types.is_float_dtype(col):
        return col.map(lambda v: str(int(v)) if pd.notna(v) and v == round(v) else ('' if pd.isna(v) else str(v)))
    return col.astype(str)


MAP_COLUMN = re.compile(r'^(chr|chrom|chromosome|pos|position|bp|cm|start|end|ref|alt|strand)$', re.I)
MAX_PLOIDY = 8
LETTER_MISSING = {'', '-', '--', 'N', 'NN', 'NA', 'NAN', 'NONE', '.', './.', '?', '0'}
HET_LETTERS = {'H'}                     # R/qtl2 and MapMaker call heterozygotes H


def _genotype_cells(df):
    """The cells that can hold genotypes: every column but the first (IDs) and marker-map
    columns (chromosome, position), which sit beside the lines in many marker x line files."""
    return df[[c for c in df.columns[1:] if not MAP_COLUMN.match(str(c))]]


def _letter_share(cells):
    """Share of non-missing cells that are genotype letters: one-letter codes from a small
    alphabet (A/B/H, B/D, nucleotides) or two-letter allele pairs (AA, AG)."""
    v = cells.astype(str).to_numpy().ravel()
    v = np.char.upper(np.char.strip(v.astype(str)))
    v = v[~np.isin(v, list(LETTER_MISSING))]
    if not len(v):
        return 0.0
    letters = np.char.isalpha(v) & (np.char.str_len(v) <= 2)
    alphabet = set(''.join(np.unique(v[letters]))) if letters.any() else set()
    return float(letters.mean()) if len(alphabet) <= 6 else 0.0


def _looks_like_genotypes(df):
    """Share of genotype cells and the format guess: dosages 0/1/2 (or -1/0/1), polyploid
    dosages 0..k, founder/allele categories, or genotype letters."""
    cells = _genotype_cells(df)
    if cells.shape[1] < 20:
        return 0.0, None
    num = cells.apply(pd.to_numeric, errors='coerce')
    vals = num.to_numpy().ravel()
    vals = vals[~np.isnan(vals)]
    if len(vals) < 0.5 * cells.size:
        share = _letter_share(cells)
        return (share, 'matrix_letters') if share > 0 else (0.0, None)
    s012 = np.isin(vals, (0, 1, 2)).mean()
    sm1 = np.isin(vals, (-1, 0, 1)).mean()
    whole = (vals == np.round(vals)) & (vals >= 0)
    distinct = np.unique(vals[whole]) if whole.any() else np.array([])
    if whole.mean() >= 0.95 and vals.max() > 2 and len(distinct) <= LONG_VALUE_MAX and max(s012, sm1) < 0.95:
        # 0..k with 0 present: a polyploid's allele dosage (tetraploid 0-4), kept as a dosage.
        # Codes without 0 (founders 1-8) are categories, one-hot encoded on reading: founder 8
        # is not 8 x founder 1.
        if distinct.min() == 0 and distinct.max() <= MAX_PLOIDY and len(distinct) >= 0.6 * (distinct.max() + 1):
            return float(whole.mean()), 'matrix_dosage'
        return float(whole.mean()), 'matrix_categorical'
    if s012 >= sm1:
        return float(s012), 'matrix_012'
    return float(sm1), 'matrix_minus1_1'


def _letters_to_dosage(df):
    """Genotype letters (lines x markers) -> dosage 0/1/2, -1 missing. Per marker, the most
    common allele is the reference: a homozygous call of it is 0, of the other allele 2, and a
    heterozygote (H, or a pair of two different letters) 1. A third allele counts as non-reference."""
    a = np.char.upper(np.char.strip(df.astype(str).to_numpy().astype(str)))
    tokens, inv = np.unique(a, return_inverse=True)
    inv = inv.reshape(a.shape)
    chars = sorted({ch for t in tokens if t not in LETTER_MISSING and t not in HET_LETTERS for ch in t})
    copies = {}                         # token -> copies of each allele character
    for c in chars:
        lut = np.zeros(len(tokens), np.int8)
        for i, t in enumerate(tokens):
            if t in LETTER_MISSING or t in HET_LETTERS:
                lut[i] = 1 if t in HET_LETTERS else 0
            elif len(t) == 1:
                lut[i] = 2 if t == c else 0
            else:
                lut[i] = t.count(c)
        copies[c] = lut[inv]
    missing = np.isin(tokens, list(LETTER_MISSING))[inv]
    het = np.isin(tokens, list(HET_LETTERS))[inv]
    count = np.stack([np.where(missing | het, 0, copies[c]).sum(0) for c in chars])   # chars x markers
    ref = count.argmax(0)
    x = np.full(a.shape, -1, np.int8)
    for k, c in enumerate(chars):
        cols = ref == k
        if cols.any():
            x[:, cols] = 2 - copies[c][:, cols]
    x[het] = 1
    x[missing] = -1
    return x


LONG_VALUE_MAX = 16       # at most this many distinct values: dosages or founder/allele categories


def _looks_long(df):
    """A long genotype table: a few columns, two or more text columns (markers, lines,
    maybe chromosome) and one value column with few distinct values - dosages 0/1/2, or
    categories such as founder codes 1-8 or founder pairs. Returns its description or None."""
    if not 3 <= df.shape[1] <= 8 or len(df) < 100:
        return None
    text = [str(c) for c in df.columns if _is_text(df[c])]
    if len(text) < 2:
        return None
    best = None
    for c in df.columns:
        v = df[c].dropna()
        n = v.nunique()
        if not 2 <= n <= LONG_VALUE_MAX or len(v) < 100:
            continue
        num = pd.to_numeric(v, errors='coerce')
        if num.notna().all():
            if not np.allclose(num, np.round(num)):
                continue
            kind = 'dosage' if set(np.unique(num)) <= {0, 1, 2} else 'categorical'
        elif _is_text(v) and v.astype(str).str.len().max() <= 24:
            kind = 'categorical'
        else:
            continue
        if str(c).lower() in ('chrom', 'chr', 'chromosome'):
            continue
        cand = {'value_column': str(c), 'kind': kind, 'categories': sorted(map(str, v.unique()))[:LONG_VALUE_MAX],
                'text_columns': [t for t in text if t != str(c)]}
        if best is None or ('genotype' in str(c).lower() or 'value' in str(c).lower()):
            best = cand
    if best and len(best['text_columns']) == 1 and not re.search(r'geno|allele|call|dosage|founder|snp',
                                                                   best['value_column'], re.I):
        return None             # one ID column and a category: a phenotype table, not genotypes
    return best if best and len(best['text_columns']) >= 1 else None


def _common_suffix(values):
    """A suffix shared by at least 90% of IDs after their last _ or - ('_TC' in MEMA004_TC)."""
    vals = [str(v) for v in values]
    tails = pd.Series([v[max(v.rfind('_'), v.rfind('-')):] for v in vals if ('_' in v or '-' in v)])
    if len(tails) < 0.9 * len(vals) or not len(tails):
        return ''
    top, n = tails.value_counts().index[0], tails.value_counts().iloc[0]
    return top if n >= 0.9 * len(vals) and 1 < len(top) <= 8 else ''


def _id_column(df):
    for c in df.columns:
        if any(h in str(c).lower() for h in ID_HINTS) and _is_text(df[c]):
            return str(c)
    for c in df.columns:
        if _is_text(df[c]):
            return str(c)
    return str(df.columns[0])


class Intake(Stage):
    name = 'intake'
    effort = 'high'      # the one genuinely open-ended judgement in the pipeline

    def needs_agent(self, ds, report, default):
        geno_tables = [t for t in report['tables'] if t.get('genotype_like', 0) > 0.9]
        if len(geno_tables) >= 2:
            same = [t for t in geno_tables if set(t['columns'][1:]) == set(geno_tables[0]['columns'][1:])]
            if len(same) >= 2:
                return True, (f'genotypes are split over {len(same)} files with the same lines (one per '
                              'chromosome?): the agent can write an adapter that joins them')
        if len(report['vcf_files']) > 1:
            return True, (f"{len(report['vcf_files'])} VCF files (one per sample or per chromosome?): intake reads "
                          'one VCF, so the agent writes an adapter that joins them')
        if default['genotypes'].get('format') == 'matrix_dosage':
            return True, ('the genotype values run 0..k beyond 2: confirm a polyploid dosage (and its ploidy) '
                          'rather than founder or allele categories')
        if not default['genotypes']['path'] and not report['vcf_files'] and not report['hapmap_files'] \
                and not any(t.get('genotype_like', 0) > 0.9 or t.get('long_format') for t in report['tables']):
            if report.get('unrecognised_files'):
                return True, ('files that may hold genotypes are in a format intake does not read: the agent '
                              'can write an adapter for them (or confirm the dataset is images only)')
            wide = [t['path'] for t in report['tables'] if t.get('n_columns', 0) >= 50 or 'error' in t]
            if wide:
                return True, (f'no recognised genotype file, but {", ".join(wide[:3])} is wide or unreadable: '
                              'the agent checks whether it holds genotypes before treating the dataset as images only')
            return False, 'no genotype file: an images-only dataset (image preparation and traits only)'
        m = [x for x in report['image_name_mappings'] if x.get('to_genotypes', True)]
        if not m or not default['genotypes']['path']:
            return True, 'no image-to-line mapping reaches the genotype IDs, or no genotype file'
        if m[0]['share'] < 0.95:
            return True, f"best mapping matches only {m[0]['share']:.0%} of images"
        # A rival reaches a different ID list; two patterns giving the same IDs are one mapping.
        rivals = [x for x in m[1:] if x['ids_from'] != m[0]['ids_from'] and x['share'] > 0.9 * m[0]['share']]
        if rivals:
            return True, 'more than one naming pattern matches most images'
        dates = [c for c in report.get('covariate_candidates', []) if c['kind'] == 'date' and not c['in_genotypes']]
        if dates and not any(c['kind'] == 'date_month' for c in default.get('covariates', [])):
            return True, 'the metadata has dates, but none is clearly the imaging date'
        return False, f"{m[0]['share']:.0%} of images map to genotyped lines ({m[0]['mapping']})"

    def digest(self, ds, report):
        return {
            'n_images': report['n_images'], 'image_extensions': report['image_extensions'],
            'top_folders': dict(list(report['image_folders'].items())[:5]),
            'image_examples': report['image_examples'][:8],
            'tables': [{k: t.get(k) for k in ('path', 'n_columns', 'id_column_guess', 'genotype_like',
                                             'genotype_format_guess', 'error')}
                       | {'columns': t.get('columns', [])[:12]} for t in report['tables'][:10]],
            'vcf_files': report['vcf_files'][:3], 'hapmap_files': report['hapmap_files'][:3],
            'image_name_mappings': report['image_name_mappings'][:5],
            'covariate_candidates': report.get('covariate_candidates', [])[:15],
        }

    def analyze(self, ds):
        cfg = ds.config()
        src = host_path(cfg.get('source', ''))
        if not src.exists():
            raise SystemExit(f'source folder not found: {src}')
        images, tables, vcfs, hapmaps, other, unknown = [], [], [], [], Counter(), []
        for p in src.rglob('*'):
            if not p.is_file():
                continue
            suf = p.suffix.lower()
            name = p.name.lower()
            if suf in IMAGE_EXTENSIONS:
                images.append(p)
            elif name.endswith(('.vcf', '.vcf.gz')):
                vcfs.append(p)
            elif name.endswith(('.hmp.txt', '.hmp.txt.gz')) or _is_hapmap(p):
                hapmaps.append(p)
            elif suf in TABLE_EXTENSIONS or name.endswith(('.csv.gz', '.tsv.gz')):
                tables.append(p)
            else:
                other[suf or p.name] += 1
                if suf in GENETIC_LIKE or p.stat().st_size > 1e5:
                    unknown.append(p)
        if not images:
            raise SystemExit(f'no images (png, jpg, tif, bmp) found under {src}')

        folders = Counter(_rel(p.parent, src) for p in images)
        exts = Counter(p.suffix.lower() for p in images)
        stems = [p.stem for p in images]

        table_reports = []
        for t in sorted(tables, key=lambda p: -p.stat().st_size)[:25]:
            try:
                head = _read_table(t, nrows=60)
            except Exception as e:  # noqa: BLE001
                table_reports.append({'path': _rel(t, src), 'error': str(e)})
                continue
            geno_share, geno_fmt = _looks_like_genotypes(head)
            try:
                long_fmt = _looks_long(_read_table(t, nrows=5000)) if geno_share < 0.9 else None
            except Exception:  # noqa: BLE001
                long_fmt = None
            idc = _id_column(head)
            numeric = [str(c) for c in head.columns if pd.api.types.is_numeric_dtype(head[c])]
            table_reports.append({
                'path': _rel(t, src), 'size_mb': round(t.stat().st_size / 1e6, 2),
                'n_columns': int(head.shape[1]), 'columns': [str(c) for c in head.columns[:40]],
                'id_column_guess': idc, 'numeric_columns': numeric[:40],
                'genotype_like': round(geno_share, 3), 'genotype_format_guess': geno_fmt, 'long_format': long_fmt,
                'head': head.iloc[:4, :12].astype(str).values.tolist(),
            })

        # Every ID a table offers, to test image-name mappings against.
        id_sets, frames = {}, {}
        for tr in table_reports:
            if 'error' in tr:
                continue
            try:
                df = _read_table(src / tr['path'])
            except Exception:  # noqa: BLE001
                continue
            frames[tr['path']] = df
            if tr['genotype_like'] > 0.9 and tr['n_columns'] > 50:
                id_sets[tr['path'] + '::rows'] = set(df.iloc[:, 0].astype(str))
                id_sets[tr['path'] + '::columns'] = set(map(str, df.columns[1:]))
            elif tr.get('long_format'):
                for c in tr['long_format']['text_columns']:
                    ids = set(df[c].astype(str).unique())
                    id_sets[f"{tr['path']}::{c}::long"] = ids
                    suf = _common_suffix(list(ids)[:5000])
                    if suf:
                        id_sets[f"{tr['path']}::{c}::long::strip{suf}"] = {i[:-len(suf)] if i.endswith(suf) else i for i in ids}
            else:
                for c in df.columns:
                    if _is_text(df[c]):
                        id_sets[f"{tr['path']}::{c}"] = set(df[c].astype(str))
                # Numeric line IDs (mice numbered 1, 4, 5 ...) are IDs too.
                idc = tr['id_column_guess']
                if idc in df.columns and not _is_text(df[idc]):
                    id_sets[f"{tr['path']}::{idc}"] = set(df[idc].astype(str))
        for v in vcfs[:3]:
            id_sets[_rel(v, src) + '::samples'] = set(_vcf_samples(v))
        for h in hapmaps[:3]:       # HapMap: the sample names follow the 11 fixed columns
            id_sets[_rel(h, src) + '::samples'] = set(_hapmap_samples(h))

        mappings = []
        tokens = [SPLIT_RE.split(s) for s in stems]
        candidates = {'whole stem': ('^(?P<line>.+)$', stems)}
        for k in range(3):
            vals = [t[k] if len(t) > k else '' for t in tokens]
            pattern = '^' + ''.join(r'[^_\-. ]+[_\-. ]+' for _ in range(k)) + r'(?P<line>[^_\-. ]+)'
            candidates[f'token {k}'] = (pattern, vals)
        for label, (pattern, vals) in candidates.items():
            for key, ids in id_sets.items():
                hit = sum(v in ids for v in vals)
                if hit:
                    mappings.append({'mapping': label, 'regex': pattern, 'ids_from': key,
                                     'images_matched': hit, 'share': round(hit / len(vals), 3)})
        # The genotype IDs. A mapping only helps if it ends there: image names that match
        # an image table's file column still need that table's line column.
        geno_keys = [k for k in id_sets if k.endswith(('::rows', '::columns', '::samples')) or '::long' in k]
        geno_ids = set().union(*(id_sets[k] for k in geno_keys)) if geno_keys else set()
        for m in mappings:
            m['to_genotypes'] = m['ids_from'] in geno_keys
        # Two hops: a table with one column matching the image names and another matching
        # the genotype IDs (an image index keyed by file, giving each file's line).
        stem_set = set(stems)
        direct = {m['ids_from'] for m in mappings if m['to_genotypes'] and m['share'] >= 0.95}
        if direct:      # the image names already are line IDs; no need for a lookup table
            frames_for_lookup = {}
        else:
            frames_for_lookup = frames
        for path, df in frames_for_lookup.items():
            text = [c for c in df.columns if _is_text(df[c])]
            fcols = [c for c in text if df[c].astype(str).map(_stem).isin(stem_set).any()]
            for fc in fcols:
                name_of = df[fc].astype(str).map(_stem)
                for lc in text:
                    if lc == fc:
                        continue
                    vals = df[lc].astype(str)
                    if not geno_ids or vals.isin(geno_ids).mean() < 0.5:
                        continue
                    lookup = dict(zip(name_of, vals))
                    hit = sum(lookup.get(s) in geno_ids for s in stems)
                    if hit:
                        key = max(geno_keys, key=lambda k: vals.isin(id_sets[k]).mean())
                        mappings.append({'mapping': 'table', 'regex': '', 'ids_from': key, 'via': f'{path}::{lc}',
                                         'table_path': path, 'filename_column': str(fc), 'line_column': str(lc),
                                         'to_genotypes': True, 'images_matched': hit,
                                         'share': round(hit / len(stems), 3)})
        # A row may list several images of one line (a plot scanned twice): the columns that each
        # map part of the images through the same line column are joined into one mapping.
        joined = {}
        for m in mappings:
            if m.get('mapping') == 'table':
                joined.setdefault((m['table_path'], m['line_column']), []).append(m)
        for (path, lc), group in joined.items():
            cols = sorted({m['filename_column'] for m in group})
            if len(cols) < 2:
                continue
            df = frames_for_lookup[path]
            vals = _id_str(df[lc]) if lc in df else None
            lookup = {}
            for fc in cols:
                lookup.update(dict(zip(df[fc].astype(str).map(_stem), vals)))
            hit = sum(lookup.get(s) in geno_ids for s in stems)
            mappings.append(dict(group[0], filename_column=cols[0], filename_columns=cols,
                                 images_matched=hit, share=round(hit / len(stems), 3)))
        mappings.sort(key=lambda m: (not m['to_genotypes'], -m['images_matched']))
        # The line IDs: the genotype ID list the best mapping reaches (rows or columns of
        # the genotype table, whichever holds the lines). A trait table, covariate table or
        # file list shares its IDs with them.
        line_ids = id_sets.get(mappings[0]['ids_from'], set()) if mappings else set()
        for tr in table_reports:
            ids = id_sets.get(f"{tr.get('path')}::{tr.get('id_column_guess')}", set())
            tr['id_overlap_with_lines'] = round(len(ids & line_ids) / len(ids), 3) if ids else 0.0
        geno_cols = set()
        for tr in table_reports:
            if tr.get('genotype_like', 0) > 0.9 and tr['path'] in frames:
                geno_cols |= {str(c).upper() for c in frames[tr['path']].columns}
        covariates = _covariate_candidates(frames, line_ids, geno_cols)

        return {
            'source': str(src),
            'n_images': len(images),
            'image_extensions': dict(exts),
            'image_folders': dict(folders.most_common(20)),
            'image_examples': [_rel(p, src) for p in images[:: max(1, len(images) // 25)][:25]],
            'tables': table_reports,
            'vcf_files': [_rel(v, src) for v in vcfs],
            'hapmap_files': [_rel(h, src) for h in hapmaps],
            'other_files': dict(other.most_common(15)),
            'unrecognised_files': [_preview(f, src) for f in sorted(unknown, key=lambda f: -f.stat().st_size)[:12]],
            'image_name_mappings': mappings[:15],
            'covariate_candidates': covariates,
        }

    def schema(self, ds, report):
        return obj({
            'image_extensions': array(string(), 'Lower-case extensions to use, e.g. [".png"].'),
            'image_subfolder': string('Folder under the source holding the images; "" for all of it.'),
            'exclude_patterns': array(string(), 'Substrings of relative paths to skip (masks, thumbnails).'),
            'line_id': obj({
                'method': string(enum=['regex', 'table']),
                'regex': string('Python regex with a named group (?P<line>...), matched against the '
                                'image file name without extension.'),
                'table_path': string('For method "table": the table listing image files; "" otherwise.'),
                'table_filename_column': string(), 'table_line_column': string(),
                'table_filename_columns': array(string(), 'Every column of that table that names image files, '
                                                'when a row lists several images of one line (a plot scanned '
                                                'twice); [] when table_filename_column alone.'),
            }),
            'genotypes': obj({
                'path': string('Relative path of the genotype file.'),
                'format': string(enum=['matrix_012', 'matrix_minus1_1', 'matrix_dosage', 'matrix_letters',
                                       'matrix_categorical', 'vcf', 'hapmap', 'long_012', 'long_categorical', 'adapter'],
                                 description='matrix_dosage: allele dosage 0..ploidy (a tetraploid is 0-4). '
                                             'matrix_letters: genotype letters (A/B/H, B/D, AA/AG/GG; H = '
                                             'heterozygote), the commonest allele per marker becoming 0. '
                                             'long_*: one row per marker and line. *_categorical: the value is a '
                                             'category (founder code, founder pair, allele): each category becomes '
                                             'its own 0/2 column per marker. adapter: none of these fits; write '
                                             'adapter_code (the contract is in d2d/genotype_adapters.py) and '
                                             'spot_checks, and leave path "" unless one file holds everything.'),
                'adapter_code': string('Format "adapter" only: Python source defining load(source) -> dict with '
                                       'lines, markers, values, kind (dosage | categorical | probability), optional '
                                       'ploidy, categories, chr, pos. Reading libraries only (numpy, pandas, gzip, '
                                       'struct, re, csv, json, pathlib, h5py, pyarrow, scipy); no writing. "" otherwise.'),
                'spot_checks': array(obj({'line': string(), 'marker': string(), 'value': string()}),
                                     'Format "adapter" only: at least 5 genotype values you read straight from the '
                                     'raw file (not through the adapter), with their line and marker IDs as the '
                                     'adapter names them. d2d checks the adapter returns the same values.'),
                'orientation': string(enum=['lines_as_rows', 'markers_as_rows', 'long']),
                'id_column': string('Column holding line IDs (lines_as_rows or long) or marker IDs.'),
                'marker_column': string('long formats: the marker (gene, SNP) column; "" otherwise.'),
                'value_column': string('long formats: the dosage or category column; "" otherwise.'),
                'id_strip_suffix': string('A suffix to remove from every genotype line ID so it matches the image '
                                          'names, e.g. "_TC" in MEMA004_TC; "" if none.'),
                'marker_map_path': string('"" if there is none or it is inside the VCF/HapMap.'),
                'marker_map_snp_column': string(), 'chr_column': string(), 'pos_column': string(),
            }),
            'traits': obj({
                'path': string('"" if the dataset has no trait table, or when the genotype adapter returns the '
                               'traits (then level "line" and the trait names in columns).'),
                'id_column': string(), 'level': string(enum=['none', 'line', 'image']),
                'columns': array(string(), 'The trait columns (measurements), not IDs or covariates.'),
            }),
            'split': obj({
                'method': string(enum=['random', 'table']),
                'test_fraction': number(),
                'table_path': string(), 'line_column': string(), 'split_column': string(),
                'test_value': string('Value in split_column that marks a test line.'),
                'ensure_coverage': boolean('When many lines share a genotype (knockouts, clones, '
                                           'repeated crosses): move test lines whose genotype never occurs '
                                           'in training into training, since nothing could predict them.'),
            }),
            'covariates': array(obj({
                'table_path': string(), 'id_column': string('Column holding line IDs.'),
                'column': string(), 'kind': string(enum=['date_month', 'category']),
            }), 'How or when lines were imaged (imaging date, sex, plate, site). Added to the genotype '
                'table as one-hot columns so batch effects are not mistaken for genetics. Never IDs, '
                'traits or the genotype itself.'),
            'pixel_size': obj({
                'um_per_px': number('Physical size of one source pixel in micrometres, 0 if unknown.'),
                'table_column': string('Image-table column with per-image pixel size, "" if none.'),
            }),
            'notes': NOTES,
        })

    def default_decision(self, ds, report):
        exts = sorted(report['image_extensions'], key=lambda e: -report['image_extensions'][e])
        maps_ = report['image_name_mappings']
        best = next((m for m in maps_ if m.get('to_genotypes', True)), maps_[0] if maps_ else None)
        tables = [t for t in report['tables'] if 'error' not in t]
        geno = max(tables, key=lambda t: (t['genotype_like'] > 0.9, t['n_columns']), default=None)
        if report['vcf_files']:
            g = {'path': report['vcf_files'][0], 'format': 'vcf', 'orientation': 'markers_as_rows',
                 'id_column': 'ID'}
        elif report['hapmap_files']:
            g = {'path': report['hapmap_files'][0], 'format': 'hapmap', 'orientation': 'markers_as_rows',
                 'id_column': 'rs#'}
        elif geno and geno['genotype_like'] > 0.9:
            rows_match = best and best['ids_from'] == geno['path'] + '::columns'
            g = {'path': geno['path'], 'format': geno['genotype_format_guess'] or 'matrix_012',
                 'orientation': 'markers_as_rows' if rows_match else 'lines_as_rows',
                 'id_column': geno['id_column_guess']}
        elif best and '::long' in best['ids_from']:
            path, idc = best['ids_from'].split('::')[:2]
            lt = next(t for t in tables if t['path'] == path)
            lf = lt['long_format']
            others = [c for c in lf['text_columns'] if c != idc and c.lower() not in ('chrom', 'chr', 'chromosome')]
            g = {'path': path, 'format': 'long_012' if lf['kind'] == 'dosage' else 'long_categorical',
                 'orientation': 'long', 'id_column': idc, 'marker_column': others[0] if others else '',
                 'value_column': lf['value_column'],
                 'id_strip_suffix': best['ids_from'].split('::strip', 1)[1] if '::strip' in best['ids_from'] else ''}
        else:
            g = {'path': '', 'format': 'matrix_012', 'orientation': 'lines_as_rows', 'id_column': ''}
        for k in ('marker_column', 'value_column', 'id_strip_suffix', 'adapter_code'):
            g.setdefault(k, '')
        g.setdefault('spot_checks', [])
        g.update(marker_map_path='', marker_map_snp_column='', chr_column='', pos_column='')
        if g['format'].startswith('long'):           # chromosome and position inside the long table
            cols = {c.lower(): c for c in next(t for t in tables if t['path'] == g['path'])['columns']}
            g.update(chr_column=cols.get('chrom', cols.get('chr', '')),
                     pos_column=cols.get('start', cols.get('pos', cols.get('position', ''))))
        maps = [t for t in tables if {'chr', 'pos'} <= {c.lower() for c in t['columns']}
                or {'chrom', 'pos'} <= {c.lower() for c in t['columns']}]
        if maps and g['format'].startswith('matrix'):
            cols = {c.lower(): c for c in maps[0]['columns']}
            g.update(marker_map_path=maps[0]['path'],
                     marker_map_snp_column=cols.get('snp', cols.get('marker', maps[0]['columns'][0])),
                     chr_column=cols.get('chr', cols.get('chrom', '')), pos_column=cols.get('pos', ''))
        # A trait table: mostly numeric, not the genotype table, IDs that match lines.
        trait = {'path': '', 'id_column': '', 'level': 'none', 'columns': []}
        ranked = []
        for t in tables:
            if t is geno or t['genotype_like'] > 0.9 or t in maps or len(t['numeric_columns']) < 1:
                continue
            # A line x line matrix (kinship, relatedness): its row IDs are also its column names.
            row_ids = {str(r[0]) for r in t.get('head', [])}
            if row_ids and len(row_ids & set(t['columns'])) >= max(1, len(row_ids) // 2):
                continue
            idc = t['id_column_guess']
            if t.get('id_overlap_with_lines', 0) > 0.5 or (best and best['ids_from'] == f"{t['path']}::{idc}"):
                cols = [c for c in t['numeric_columns'] if c != idc and not ID_LIKE.search(c)
                        and not NUMERIC_COVARIATE.search(c) and not COUNT_COLUMN.search(c)][:30]
                if not cols:
                    continue
                name = t['path'].lower()
                score = (3 * any(k in name for k in ('pheno', 'trait', 'mean', 'measure'))
                         - 3 * any(k in name for k in ('kinship', 'relat', 'grm'))
                         - 2 * any(k in name for k in ('cross', 'covar', 'founder', 'info', 'pedigree'))
                         - 2 * any(k in name for k in ('answer_key', 'genetic_value', 'truth')))  # simulation truth: after observed phenotypes
                ranked.append((score, len(cols), {'path': t['path'], 'id_column': idc, 'level': 'line', 'columns': cols}))
        if ranked:
            trait = max(ranked, key=lambda r: (r[0], r[1]))[2]
        split = {'method': 'random', 'test_fraction': 0.15, 'table_path': '', 'line_column': '',
                 'split_column': '', 'test_value': 'test', 'ensure_coverage': True}
        for t in tables:
            for c in t['columns']:
                if 'split' in c.lower():
                    split = {'method': 'table', 'test_fraction': 0.15, 'table_path': t['path'],
                             'line_column': t['id_column_guess'], 'split_column': c, 'test_value': 'test',
                             'ensure_coverage': True}
        if best and best['mapping'] == 'table':
            line_id = {'method': 'table', 'regex': '', 'table_path': best['table_path'],
                       'table_filename_column': best['filename_column'], 'table_line_column': best['line_column'],
                       'table_filename_columns': best.get('filename_columns', [])}
        else:
            line_id = {'method': 'regex', 'regex': best['regex'] if best else '^(?P<line>.+)$',
                       'table_path': '', 'table_filename_column': '', 'table_line_column': '',
                       'table_filename_columns': []}
        # Covariates: every hinted category, and the imaging date (by month) when one date
        # column clearly is it. Several undistinguished dates are left to the agent.
        cands = [c for c in report.get('covariate_candidates', []) if not c['in_genotypes']]
        dates = [c for c in cands if c['kind'] == 'date']
        img_dates = [c for c in dates if IMAGING_DATE_HINT.search(c['column'])]
        chosen = [c for c in cands if c['kind'] == 'category' and c['hinted']]
        if len({c['column'] for c in img_dates}) == 1 or len({c['column'] for c in dates}) == 1:
            chosen.append((img_dates or dates)[0])
        seen = set()
        chosen = [c for c in chosen if not (c['column'] in seen or seen.add(c['column']))]
        covariates = [{'table_path': c['table_path'], 'id_column': c['id_column'], 'column': c['column'],
                       'kind': 'date_month' if c['kind'] == 'date' else 'category'} for c in chosen]
        return {
            'image_extensions': exts,
            'image_subfolder': '',
            # Never a pattern that names most images: a dataset can call its full-size photos
            # '*.thumb.jpg' (the maize tassels), and excluding 'thumb' would drop every image.
            'exclude_patterns': [x for x in ('mask', 'thumb')
                                 if sum(x in e.lower() for e in report['image_examples']) < 0.5 * max(len(report['image_examples']), 1)],
            'line_id': line_id,
            'genotypes': g, 'traits': trait, 'split': split, 'covariates': covariates,
            'pixel_size': {'um_per_px': 0.0, 'table_column': ''},
            'notes': (f"Rule-based guess: line ID from the image name ({best['mapping']}, matches "
                      f"{best['share']:.0%} of images against {best['ids_from']})." if best else
                      'Rule-based guess: no image-name pattern matched any ID list; check the line mapping.'),
        }

    def prompt(self, ds, report):
        return ('Work out how this dataset is organised: which images to use, how each image '
                'maps to its line (genotype), which file holds the genotypes and in what format, '
                'whether there is a trait table, and how to split lines into train and test. '
                'Prefer the mapping that matches the most images and ends at the genotype IDs. '
                'Masks, thumbnails and calibration images are not training images. Choose the '
                'covariates: columns that say how or when a line was imaged (imaging date, sex, '
                'plate, site, camera), not IDs, traits or the genotype; when several dates exist, '
                'pick the one the images were taken on.')

    def apply(self, ds, d):
        src = host_path(ds.config()['source'])
        global _AGENT_FILES
        _AGENT_FILES = ds.stage_dir('intake') / AGENT_FILES
        base = src / d['image_subfolder'] if d['image_subfolder'] else src
        exts = {e.lower() if e.startswith('.') else '.' + e.lower() for e in d['image_extensions']}
        paths = sorted(p for p in base.rglob('*') if p.is_file() and p.suffix.lower() in exts
                       and not any(x.lower() in _rel(p, src).lower() for x in d['exclude_patterns'] if x))
        if not d['genotypes']['path'] and d['genotypes'].get('format') != 'adapter':
            return _images_only(ds, d, src, paths)

        # Genotypes -> lines x markers, 0/1/2, -1 missing.
        lines, markers, dosage, snp_map = _load_genotypes(src, d['genotypes'], ds=ds)
        ds.genetic_dir.mkdir(parents=True, exist_ok=True)
        frame = pd.DataFrame(dosage, index=pd.Index(lines, name='line'), columns=markers)
        groups = _genotype_groups(frame)         # before covariates: lines with identical genotypes
        cov_raw, cov_cols = _covariates(src, d.get('covariates', []), lines)
        if len(cov_cols.columns):
            frame = pd.concat([frame, cov_cols], axis=1)
            snp_map = pd.concat([snp_map, pd.DataFrame({'snp': cov_cols.columns, 'chr': 'covariate',
                                                        'pos': np.arange(len(cov_cols.columns))})],
                                ignore_index=True)
        ds.metadata_dir.mkdir(parents=True, exist_ok=True)
        if len(cov_raw.columns):
            cov_raw.to_csv(ds.metadata_dir / 'line_covariates.csv', index_label='line')
        elif (ds.metadata_dir / 'line_covariates.csv').exists():
            (ds.metadata_dir / 'line_covariates.csv').unlink()
        frame.to_csv(ds.genotypes_path, compression='gzip')
        snp_map.to_csv(ds.snp_map_path, index=False)
        line_set = set(lines)

        # Image -> line.
        if d['line_id']['method'] == 'table':
            t = _read_table(_at(src, d['line_id']['table_path']))
            fcols = d['line_id'].get('table_filename_columns') or [d['line_id']['table_filename_column']]
            name_to_line = {}
            for fc in fcols:
                name_to_line.update(dict(zip(t[fc].astype(str).map(_fname), _id_str(t[d['line_id']['table_line_column']]))))
            line_of = lambda p: name_to_line.get(p.name, name_to_line.get(p.stem))  # noqa: E731
        else:
            rx = re.compile(d['line_id']['regex'])
            def line_of(p):
                m = rx.search(p.stem)
                return m.group('line') if m else None
        px_col = d['pixel_size']['table_column']
        px_map = {}
        if px_col and d['line_id']['method'] == 'table':
            for fc in fcols:
                px_map.update(zip(t[fc].astype(str).map(_fname), pd.to_numeric(t[px_col], errors='coerce')))
        rows, unmatched = [], []
        for i, p in enumerate(paths):
            line = line_of(p)
            if line is None or line not in line_set:
                unmatched.append(_rel(p, src))
                continue
            rows.append({'image_id': f'{_slug(line)}_{i:06d}', 'line': line, 'relpath': _rel(p, src),
                         'source_path': str(p),
                         'pixel_size_um': px_map.get(p.name, d['pixel_size']['um_per_px'] or np.nan)})
        if not rows:
            raise SystemExit(f'no image matched a genotyped line ({len(unmatched)} unmatched); '
                             'check the line_id mapping and the genotype ID column')
        index = pd.DataFrame(rows)
        ds.metadata_dir.mkdir(parents=True, exist_ok=True)
        index.to_csv(ds.image_index_path, index=False)
        pd.Series(unmatched, name='relpath').to_csv(ds.metadata_dir / 'unmatched_images.csv', index=False)

        # Traits (line means or per image).
        n_traits = 0
        adapter_traits = ds.dataset_dir / 'adapter' / 'traits.csv'
        if d['traits']['level'] != 'none' and not d['traits']['path'] and d['genotypes'].get('format') == 'adapter' \
                and adapter_traits.exists():
            # Traits the genotype adapter read from the same file (an R object's phenotype table).
            t = pd.read_csv(adapter_traits, dtype={'line': str})
            cols = [c for c in (d['traits']['columns'] or [c for c in t.columns if c != 'line']) if c in t.columns]
            t[['line'] + cols].to_csv(ds.traits_path, index=False)
            n_traits = len(cols)
        elif d['traits']['level'] != 'none' and d['traits']['path']:
            t = _read_table(_at(src, d['traits']['path']))
            cols = [c for c in d['traits']['columns'] if c in t.columns]
            out = t[[d['traits']['id_column']] + cols].copy()
            out[cols] = out[cols].apply(pd.to_numeric, errors='coerce')
            if d['traits']['level'] == 'image':
                key = out[d['traits']['id_column']].astype(str).map(_stem)
                by_stem = dict(zip(index.relpath.map(lambda r: Path(r).stem), index.image_id))
                out.insert(0, 'image_id', key.map(by_stem))
                out = out.dropna(subset=['image_id']).merge(index[['image_id', 'line']], on='image_id')
                out = out.drop(columns=[d['traits']['id_column']])     # the file name, now image_id
            else:
                out = out.rename(columns={d['traits']['id_column']: 'line'})
                out['line'] = _id_str(out['line'])
            out.to_csv(ds.traits_path, index=False)
            n_traits = len(cols)

        # Split, over lines that have both images and genotypes.
        imaged = sorted(index.line.unique())
        grp = groups.reindex(imaged)
        sizes = grp.map(grp.value_counts())
        repeated = bool((sizes >= 2).mean() > 0.5)       # most lines share their genotype with others
        sp = d['split']
        if sp['method'] == 'table' and sp['table_path']:
            t = _read_table(_at(src, sp['table_path']))
            test = set(t.loc[t[sp['split_column']].astype(str) == sp['test_value'],
                             sp['line_column']].astype(str))
        elif repeated:
            # Stratified: each genotype group gives test_fraction of its lines; groups of
            # fewer than MIN_GROUP_FOR_TEST lines stay in training, so every test genotype
            # also occurs in training.
            rng = np.random.default_rng(0)
            test = set()
            for _, members in grp.groupby(grp):
                m = list(members.index)
                if len(m) >= MIN_GROUP_FOR_TEST:
                    rng.shuffle(m)
                    test |= set(m[:max(1, int(round(sp['test_fraction'] * len(m))))])
        else:
            rng = np.random.default_rng(0)
            shuffled = list(imaged)
            rng.shuffle(shuffled)
            test = set(shuffled[:int(round(sp['test_fraction'] * len(shuffled)))])
        test &= set(imaged)
        # Coverage: with repeated genotypes, a test line whose genotype never occurs in
        # training cannot be predicted from anything the model saw.
        uncovered = set()
        if repeated:
            train_groups = set(grp[[l for l in imaged if l not in test]])
            uncovered = {l for l in test if grp[l] not in train_groups}
            if uncovered and sp.get('ensure_coverage', True):
                test -= uncovered
        pd.DataFrame({'line': imaged, 'split_random': ['test' if l in test else 'train' for l in imaged]}
                     ).to_csv(ds.split_path, index=False)
        coverage = {'design': 'repeated genotypes' if repeated else 'one line per genotype',
                    'genotype_groups': int(grp.nunique()), 'test_lines': len(test),
                    'test_lines_without_training_genotype': len(uncovered),
                    'moved_to_training': len(uncovered) if sp.get('ensure_coverage', True) else 0}
        if uncovered:
            ds.log('intake', f"{len(uncovered)} test lines had a genotype never seen in training"
                   + (' and were moved to training' if sp.get('ensure_coverage', True) else ''), level='warning')

        ds.update_config(pipeline={'splits': ['split_random'], 'has_traits': n_traits > 0,
                                   'pixel_size_um': d['pixel_size']['um_per_px'] or None})
        write_json(ds.stage_dir('intake') / 'summary.json', {
            'images': len(index), 'lines_with_images': len(imaged), 'genotyped_lines': len(lines),
            'markers': len(markers), 'covariate_columns': list(cov_cols.columns)[:50],
            'n_covariate_columns': int(len(cov_cols.columns)), 'unmatched_images': len(unmatched),
            'traits': n_traits, 'split_coverage': coverage})
        return {'summary': f'{len(index)} images from {len(imaged)} lines, {len(markers)} markers'
                           + (f' + {len(cov_cols.columns)} covariate columns ({", ".join(cov_raw.columns)})'
                              if len(cov_cols.columns) else '')
                           + f', {n_traits} traits; {len(unmatched)} images unmatched'
                           + (f'; {len(uncovered)} test lines with an unseen genotype moved to training'
                              if coverage['moved_to_training'] else ''),
                'images': len(index), 'lines': len(imaged), 'markers': len(markers),
                'covariate_columns': int(len(cov_cols.columns)), 'unmatched_images': len(unmatched),
                'traits': n_traits, 'split_coverage': coverage}


def _images_only(ds, d, src, paths):
    """No genotypes: every image is its own line, all in training. Image preparation and the
    traits stage (measurement, segmentation models, mask check) work as usual; the genetic
    stages have nothing to run on."""
    rows = [{'image_id': f'{_slug(p.stem)}_{i:06d}', 'line': f'{_slug(p.stem)}_{i:06d}', 'relpath': _rel(p, src),
             'source_path': str(p), 'pixel_size_um': d['pixel_size']['um_per_px'] or np.nan}
            for i, p in enumerate(paths)]
    if not rows:
        raise SystemExit('no images to use')
    index = pd.DataFrame(rows)
    ds.metadata_dir.mkdir(parents=True, exist_ok=True)
    index.to_csv(ds.image_index_path, index=False)
    pd.DataFrame({'line': index.line, 'split_random': 'train'}).to_csv(ds.split_path, index=False)
    ds.update_config(pipeline={'splits': ['split_random'], 'has_traits': False, 'images_only': True,
                               'pixel_size_um': d['pixel_size']['um_per_px'] or None})
    write_json(ds.stage_dir('intake') / 'summary.json', {'images': len(index), 'images_only': True})
    return {'summary': f'{len(index)} images, no genotypes (images-only: preparation and traits)',
            'images': len(index), 'lines': len(index), 'markers': 0, 'images_only': True}


def _parse_dates(s):
    s = s.dropna().astype(str)
    if not len(s) or s.str.fullmatch(r'-?\d+(\.\d+)?').mean() > 0.5:    # plain numbers are not dates
        return None
    d = pd.to_datetime(s, errors='coerce', utc=True, format='mixed')
    return d if d.notna().mean() > 0.9 else None


def _covariate_candidates(frames, line_ids, geno_cols):
    """Columns of per-line tables that could be covariates: a few levels each, not IDs,
    not numbers (except dates), keyed by a column of genotyped line IDs."""
    out = []
    for path, df in frames.items():
        idc = next((c for c in df.columns if _is_text(df[c]) and df[c].astype(str).isin(line_ids).mean() > 0.5),
                   None)
        if idc is None:
            continue
        for c in df.columns:
            if c == idc or ID_LIKE.search(str(c)) or 'split' in str(c).lower():
                continue
            col = df[c]
            dates = _parse_dates(col) if _is_text(col) else None
            if dates is not None:
                levels = dates.dt.strftime('%Y-%m').nunique()
                kind = 'date'
            elif _is_text(col):
                levels = col.nunique()
                kind = 'category'
                if not 2 <= levels <= MAX_LEVELS or levels > 0.5 * len(col.dropna()):
                    continue
            else:
                continue
            name = str(c)
            out.append({'table_path': path, 'id_column': str(idc), 'column': name, 'kind': kind,
                        'levels': int(levels), 'hinted': bool(COVARIATE_HINT.search(name)),
                        'examples': [str(v) for v in col.dropna().unique()[:3]],
                        'in_genotypes': any(g.startswith(name.upper() + '_') for g in geno_cols)
                                        or (kind == 'date' and any(g.startswith('BATCH_') for g in geno_cols))})
    out.sort(key=lambda c: (not c['hinted'], c['kind'] != 'date'))
    return out


def _covariates(src, specs, lines):
    """One value per line for each covariate (dates as YYYY-MM), and their one-hot columns:
    a two-level category becomes one column, anything else one column per level."""
    raw = pd.DataFrame(index=pd.Index(lines, name='line'))
    for s in specs:
        t = _read_table(_at(src, s['table_path']))
        if s['column'] not in t or s['id_column'] not in t:
            continue
        v = t[[s['id_column'], s['column']]].dropna()
        v[s['id_column']] = v[s['id_column']].astype(str)
        if s['kind'] == 'date_month':
            v[s['column']] = pd.to_datetime(v[s['column']].astype(str), errors='coerce', utc=True,
                                            format='mixed').dt.strftime('%Y-%m')
        per_line = v.dropna().groupby(s['id_column'])[s['column']].agg(lambda x: x.astype(str).mode().iat[0])
        raw[_slug(s['column'])] = per_line.reindex(raw.index)
    cols = []
    for c in raw.columns:
        levels = sorted(raw[c].dropna().unique())
        if len(levels) < 2:
            continue
        keep = levels[1:] if len(levels) == 2 else levels
        prefix = 'BATCH' if c and any(h in c.lower() for h in ('date', 'month')) else c.upper()
        for lv in keep:
            cols.append(pd.Series((raw[c] == lv).astype(np.int8), name=f'{prefix}_{_slug(str(lv))}'))
    onehot = pd.concat(cols, axis=1) if cols else pd.DataFrame(index=raw.index)
    return raw, onehot


def _genotype_groups(frame):
    """Lines with identical genotype rows share a group id."""
    h = pd.util.hash_pandas_object(frame, index=False)
    return pd.Series(pd.factorize(h)[0], index=frame.index.astype(str))


def _slug(s):
    return re.sub(r'[^A-Za-z0-9]+', '-', str(s)).strip('-')[:40] or 'line'


def _vcf_samples(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', errors='replace') as f:
        for line in f:
            if line.startswith('#CHROM'):
                return line.rstrip('\n').split('\t')[9:]
    return []


def _is_hapmap(p):
    """A HapMap file named without '.hmp.' (e.g. 'zeagbsv27impv5hmp.txt.gz'), known by its header,
    whose first columns are rs#, alleles, chrom, pos."""
    name = p.name.lower()
    if not name.endswith(('.txt', '.txt.gz', '.tsv', '.tsv.gz')):
        return False
    try:
        head = [c.strip().lower() for c in _hapmap_header(p)[0][:4]]
    except (OSError, UnicodeDecodeError, EOFError):
        return False
    return head[:1] == ['rs#'] and 'chrom' in head


# Files the intake agent writes itself (a table joined from several years, a cleaned sample sheet)
# live in the intake stage folder under agent_files/, and a decision names them as
# 'agent_files/<name>'. Relative, so the decision works wherever the workspace is.
AGENT_FILES = 'agent_files'
_AGENT_FILES = None


def _at(src, rel):
    """A path named in the decision: in the agent's own files when it starts with agent_files/,
    else in the source folder."""
    r = str(rel).replace(chr(92), '/')
    if r.startswith(AGENT_FILES + '/') and _AGENT_FILES is not None:
        return _AGENT_FILES / r[len(AGENT_FILES) + 1:]
    return src / rel


def _hapmap_header(path):
    """The HapMap header row's columns and the number of '##' metadata lines above it (TASSEL
    writes one '##SAMPLE=<...>' line per sample there)."""
    opener = gzip.open if str(path).endswith('.gz') else open
    skipped = 0
    with opener(path, 'rt', errors='replace') as f:
        for line in f:
            if line.startswith('##'):
                skipped += 1
                if skipped > 1_000_000:
                    break
                continue
            return line.rstrip(chr(13) + chr(10)).split(chr(9)), skipped
    return [], skipped


def _hapmap_samples(path):
    return [s.strip() for s in _hapmap_header(path)[0][11:]]


def _load_genotypes(src, g, ds=None):
    if g['format'] == 'adapter':
        return _load_with_adapter(src, g, ds)
    path = _at(src, g['path'])
    if not g['path'] or not path.exists():
        raise SystemExit(f'genotype file not found: {g["path"]!r}')
    if g['format'] == 'vcf':
        return _read_vcf(path)
    if g['format'] == 'hapmap':
        return _read_hapmap(path)
    if g['format'].startswith('long'):
        return _read_long(path, g)
    df = _read_table(path)
    idc = g['id_column'] if g['id_column'] in df.columns else df.columns[0]
    df = df.set_index(idc)
    inline_map = None
    if g['orientation'] == 'markers_as_rows':
        # Chromosome and position columns beside the lines: the marker map, not lines.
        mc = [c for c in df.columns if MAP_COLUMN.match(str(c))]
        if mc:
            names = {str(c).lower(): c for c in mc}
            chr_c = next((names[k] for k in ('chr', 'chrom', 'chromosome') if k in names), None)
            pos_c = next((names[k] for k in ('pos', 'position', 'bp', 'start') if k in names), None)
            inline_map = pd.DataFrame({'snp': df.index.astype(str),
                                       'chr': df[chr_c].astype(str).values if chr_c else 0,
                                       'pos': pd.to_numeric(df[pos_c], errors='coerce').values if pos_c else -1})
            df = df.drop(columns=mc)
        df = df.T
    lines = [str(x) for x in df.index]
    markers = [str(c) for c in df.columns]
    if g['format'] == 'matrix_categorical':
        from ..genotype_adapters import onehot
        raw = df.apply(pd.to_numeric, errors='coerce').to_numpy(dtype=np.float32)
        labels = sorted(int(v) for v in np.unique(raw[np.isfinite(raw)]))
        lut = {v: i for i, v in enumerate(labels)}
        codes = np.full(raw.shape, -1, np.int16)
        ok = np.isfinite(raw)
        codes[ok] = np.vectorize(lambda v: lut[int(v)])(raw[ok])
        cols, x, keep = onehot(codes, markers, labels)
        return lines, cols, x, pd.DataFrame({'snp': cols, 'chr': 0, 'pos': keep})
    if g['format'] == 'matrix_letters':
        x = _letters_to_dosage(df)
    else:
        x = df.apply(pd.to_numeric, errors='coerce').to_numpy(dtype=np.float32)
        if g['format'] == 'matrix_minus1_1':
            x = x + 1
        # Polyploid dosages keep their range (0..ploidy): the encoders standardise each marker.
        top = int(min(np.nanmax(x), MAX_PLOIDY)) if g['format'] == 'matrix_dosage' and np.isfinite(x).any() else 2
        x = np.where(np.isnan(x), -1, np.clip(np.round(x), 0, top)).astype(np.int8)
    if g['marker_map_path']:
        m = _read_table(_at(src, g['marker_map_path']))
        m = m.rename(columns={g['marker_map_snp_column']: 'snp', g['chr_column']: 'chr', g['pos_column']: 'pos'})
        m['snp'] = m['snp'].astype(str)
        snp_map = pd.DataFrame({'snp': markers}).merge(m[['snp', 'chr', 'pos']], on='snp', how='left')
        snp_map['chr'] = snp_map['chr'].fillna(0)
        snp_map['pos'] = snp_map['pos'].fillna(-1)
    elif inline_map is not None:
        snp_map = inline_map.reset_index(drop=True)
    else:
        snp_map = pd.DataFrame({'snp': markers, 'chr': 0, 'pos': np.arange(len(markers))})
    return lines, markers, x, snp_map


GENETIC_LIKE = {'.bed', '.bim', '.fam', '.pgen', '.pvar', '.psam', '.bgen', '.npy', '.npz', '.h5', '.hdf5',
                '.rds', '.rdata', '.rda', '.geno', '.ped', '.map', '.gds', '.zarr', '.txt', '.dat'}


def _preview(path, src):
    """What an unrecognised file looks like, for the agent: size and its first bytes (text, or hex)."""
    with path.open('rb') as f:
        head = f.read(600)
    try:
        shown = chr(10).join(head.decode('utf-8').splitlines()[:8])[:500]
        kind = 'text'
    except UnicodeDecodeError:
        shown, kind = head[:48].hex(' '), 'binary'
    return {'path': _rel(path, src), 'size_mb': round(path.stat().st_size / 1e6, 3), 'kind': kind, 'head': shown}


def _kinship(src):
    """A line x line relatedness matrix shipped with the dataset (its row IDs are also its
    column names), to check an adapter's genotypes against; None if there is none."""
    for p in sorted(src.rglob('*')):
        if not p.is_file() or p.suffix.lower() not in TABLE_EXTENSIONS or p.stat().st_size > 5e8:
            continue
        try:
            head = _read_table(p, nrows=5)
        except Exception:  # noqa: BLE001
            continue
        if head.shape[1] > 10 and len({str(v) for v in head.iloc[:, 0]} & {str(c) for c in head.columns}) >= 3:
            k = _read_table(p).set_index(head.columns[0])
            k.index, k.columns = k.index.astype(str), k.columns.astype(str)
            return k.apply(pd.to_numeric, errors='coerce')
    return None


def _load_with_adapter(src, g, ds):
    """Genotypes through the agent's adapter: static check, its own process, verification, then
    d2d's table. A failed check stops intake with the report, for the agent to fix the adapter."""
    from .. import genotype_adapters as GA
    workdir = (ds.dataset_dir if ds is not None else src) / 'adapter'
    (workdir / 'traits.csv').unlink(missing_ok=True)       # never a previous run's traits
    try:
        result = GA.run(g.get('adapter_code') or '', src, workdir)
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f'genotype adapter: {e}')
    kin = _kinship(src)
    if kin is None and result.get('kinship'):           # a relatedness matrix stored with the genotypes
        k = result['kinship']
        kin = pd.DataFrame(k['matrix'], index=k['lines'], columns=k['lines']).apply(pd.to_numeric, errors='coerce')
    report = GA.verify(result, g.get('spot_checks') or [], kin)
    write_json(workdir / 'verification.json', report)
    if not report['ok']:
        failed = [f"{c['check']}: {c['detail']}" for c in report['checks'] if not c['ok']]
        raise SystemExit('genotype adapter failed verification: ' + ' | '.join(failed))
    lines, cols, x, snp_map = GA.to_matrix(result)
    suf = g.get('id_strip_suffix') or ''
    if suf:
        lines = [l[:-len(suf)] if l.endswith(suf) else l for l in lines]
    if result.get('traits'):                            # phenotypes stored with the genotypes
        t = result['traits']
        tr = pd.DataFrame(t['columns'])
        tr.insert(0, 'line', [l[:-len(suf)] if suf and l.endswith(suf) else l for l in t['lines']])
        tr.to_csv(workdir / 'traits.csv', index=False)
    return lines, cols, x, snp_map


def _read_long(path, g):
    """One row per (marker, line) -> lines x markers. A dosage table gives 0/1/2 directly;
    a categorical one (founder codes, founder pairs) becomes one 0/2 column per marker and
    category, kept when the category is neither absent nor universal."""
    df = _read_table(path)
    ids = df[g['id_column']].astype(str)
    suf = g.get('id_strip_suffix') or ''
    if suf:
        ids = ids.where(~ids.str.endswith(suf), ids.str[:-len(suf)])
    li, lines = pd.factorize(ids, sort=True)
    mi, markers = pd.factorize(df[g['marker_column']].astype(str), sort=False)
    nl, nm = len(lines), len(markers)
    if g['format'] == 'long_012':
        x = np.full((nl, nm), -1, np.int8)
        v = pd.to_numeric(df[g['value_column']], errors='coerce').to_numpy()
        ok = np.isfinite(v)
        x[li[ok], mi[ok]] = np.clip(np.round(v[ok]), 0, 2).astype(np.int8)
        cols = [str(m) for m in markers]
        keep_marker = np.arange(nm)
    else:
        ci, cats = pd.factorize(df[g['value_column']].astype(str), sort=True)
        codes = np.full((nl, nm), -1, np.int16)
        codes[li, mi] = ci
        blocks, cols, keep_marker = [], [], []
        for k, cat in enumerate(cats):
            has = codes == k
            n = has.sum(0)
            use = np.flatnonzero((n >= 2) & (n <= nl - 2))      # informative: some lines carry it, some not
            if not len(use):
                continue
            col = np.where(has[:, use], 2, 0).astype(np.int8)
            col[codes[:, use] < 0] = -1
            blocks.append(col)
            cols += [f'{markers[j]}|{cat}' for j in use]
            keep_marker += list(use)
        x = np.hstack(blocks) if blocks else np.zeros((nl, 0), np.int8)
        keep_marker = np.asarray(keep_marker, int)
    chr_ = pos = None
    if g.get('chr_column') and g['chr_column'] in df:
        first = df.drop_duplicates(g['marker_column']).set_index(g['marker_column'])
        chrs = first[g['chr_column']].astype(str).str.replace('^chr', '', regex=True, case=False)
        chr_ = chrs.reindex([str(m) for m in markers]).to_numpy()
        if g.get('pos_column') and g['pos_column'] in first:
            pos = pd.to_numeric(first[g['pos_column']], errors='coerce').reindex([str(m) for m in markers]).to_numpy()
    snp_map = pd.DataFrame({'snp': cols,
                            'chr': chr_[keep_marker] if chr_ is not None else 0,
                            'pos': pos[keep_marker] if pos is not None else np.arange(len(cols))})
    snp_map['chr'] = snp_map['chr'].fillna(0)
    snp_map['pos'] = snp_map['pos'].fillna(-1)
    return [str(l) for l in lines], cols, x, snp_map


def _read_vcf(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    samples, rows, ids, chrs, poss = None, [], [], [], []
    with opener(path, 'rt', errors='replace') as f:
        for line in f:
            if line.startswith('##'):
                continue
            parts = line.rstrip('\n').split('\t')
            if line.startswith('#CHROM'):
                samples = parts[9:]
                continue
            fmt = parts[8].split(':')
            gi = fmt.index('GT') if 'GT' in fmt else 0
            dos = []
            for call in parts[9:]:
                gt = call.split(':')[gi].replace('|', '/')
                if '.' in gt:
                    dos.append(-1)
                else:
                    dos.append(sum(a != '0' for a in gt.split('/')))
            rows.append(dos)
            ids.append(parts[2] if parts[2] != '.' else f'{parts[0]}_{parts[1]}')
            chrs.append(parts[0])
            poss.append(int(parts[1]))
    x = np.array(rows, dtype=np.int8).T
    return samples, ids, np.clip(x, -1, 2), pd.DataFrame({'snp': ids, 'chr': chrs, 'pos': poss})


# HapMap calls: two letters ('AG'), two letters with a slash ('A/G') or one IUPAC letter, where
# R, Y, S, W, K, M are heterozygous and N (or anything else) is missing.
_IUPAC = {'A': 'AA', 'C': 'CC', 'G': 'GG', 'T': 'TT', 'R': 'AG', 'Y': 'CT', 'S': 'CG', 'W': 'AT',
          'K': 'GT', 'M': 'AC'}


def _hapmap_call(c):
    """(first, second) allele of one HapMap call as A=1, C=2, G=3, T=4; (0, 0) when missing."""
    c = str(c).strip().upper().replace('/', '')
    c = _IUPAC.get(c, 'NN') if len(c) == 1 else c
    if len(c) != 2 or any(a not in 'ACGT' for a in c):
        return 0, 0
    return 'ACGT'.index(c[0]) + 1, 'ACGT'.index(c[1]) + 1


def _hapmap_alleles(calls):
    """Two uint8 arrays (first and second allele, 0 missing) for an array of HapMap call strings:
    the few distinct strings are decoded once and mapped back."""
    codes, uniq = pd.factorize(calls.ravel())
    table = np.array([_hapmap_call(u) for u in uniq] + [(0, 0)], np.uint8)   # code -1 -> last row
    pairs = table[codes].reshape(*calls.shape, 2)
    return pairs[..., 0], pairs[..., 1]


def _read_hapmap(path, chunk=20000):
    """HapMap (markers as rows, 11 fixed columns, then one column per sample) as dosage of the
    minor allele, -1 missing. Read in chunks with '##' metadata lines skipped."""
    cols, skip = _hapmap_header(path)
    samples = [s.strip() for s in cols[11:]]
    xs, maps = [], []
    for df in pd.read_csv(path, sep='	', skiprows=skip, dtype=str, chunksize=chunk, keep_default_na=False):
        a1, a2 = _hapmap_alleles(df.iloc[:, 11:].to_numpy())
        counts = np.stack([(a1 == k).sum(1) + (a2 == k).sum(1) for k in (1, 2, 3, 4)], 1)
        major = (counts.argmax(1) + 1).astype(np.uint8)[:, None]
        x = ((a1 != major).astype(np.int8) + (a2 != major).astype(np.int8))
        x[a1 == 0] = -1
        x[counts.sum(1) == 0] = -1
        xs.append(x)
        maps.append(pd.DataFrame({'snp': df.iloc[:, 0].astype(str), 'chr': df.iloc[:, 2], 'pos': df.iloc[:, 3]}))
    x = np.concatenate(xs) if xs else np.zeros((0, len(samples)), np.int8)
    snp_map = pd.concat(maps, ignore_index=True) if maps else pd.DataFrame(columns=['snp', 'chr', 'pos'])
    return samples, list(snp_map.snp), x.T, snp_map
