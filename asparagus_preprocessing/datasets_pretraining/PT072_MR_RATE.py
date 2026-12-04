import glob
import json
import logging
import os
import pandas as pd
import re
import shutil
from asparagus_preprocessing.configs.preprocessing_presets import (
    get_FOMO300K_saving_config,
    get_noresampling_preprocessing_config,
)
from asparagus_preprocessing.paths import get_data_path, get_source_path
from asparagus_preprocessing.utils.bids import (
    extract_demographics,
    rename_files_with_mapping,
)
from asparagus_preprocessing.utils.dataclasses import DatasetConfig
from asparagus_preprocessing.utils.detect import recursive_find_and_group_files, recursive_find_files
from asparagus_preprocessing.utils.metadata_generation import postprocess_standard_dataset
from asparagus_preprocessing.utils.mp import multiprocess_mri_dwi_pet_perf_cases
from asparagus_preprocessing.utils.parser import asparagus_parser
from asparagus_preprocessing.utils.path import get_image_output_paths, prepare_target_dir

logger = logging.getLogger(__name__)

# Column names in metadata/batch*_metadata.csv
PATIENT_COL, STUDY_COL, SERIES_COL = "patient_uid", "study_uid", "series_id"
AGE_COL, SEX_COL = "Patient'sAge", "Patient'sSex"

# Pathology labels (one row per study_uid, one 0/1 column per finding) -> session-level `group`.
LABELS_REL = os.path.join("pathology_labels", "mrrate_labels.csv")
NO_FINDING = ""  # all-zero labels -> empty group, same as studies missing from the labels file

# Raw MRI parameter columns preserved verbatim in each JSON sidecar.
PARAM_COLS = [
    "Modality",
    "is_derived",
    "sequence_family",
    "SeriesNumber",
    "is_localizer",
    "is_subtraction",
    "is_center_modality",
    "anon_study_date",
    "ProtocolName",
    "dwi_sub_type",
    "FlipAngle",
    "TI_ms",
    "TE_ms",
    "TR_ms",
    "FieldStrength_T",
    "Manufacturer",
    "Manufacturer'sModelName",
    "AcquisitionDuration",
    "AcquisitionMatrix",
    "AcquisitionNumber",
    "ScanOptions",
    "SequenceVariant",
    "SliceThickness",
    "SoftwareVersions",
    "MRAcquisitionType",
]

# BIDS field (read into mri_info.tsv) -> CSV column. Unlisted fields stay None in the
# tsv but remain in the JSON. TE/TR/TI are converted ms -> s.
BIDS_ALIASES = {
    "Modality": "Modality",
    "MagneticFieldStrength": "FieldStrength_T",
    "Manufacturer": "Manufacturer",
    "ManufacturersModelName": "Manufacturer'sModelName",
    "ProtocolName": "ProtocolName",
    "SeriesDescription": "SeriesDescription",
    "SequenceName": "sequence_family",
    "EchoTime": "TE_ms",
    "RepetitionTime": "TR_ms",
    "InversionTime": "TI_ms",
    "FlipAngle": "FlipAngle",
    "ScanOptions": "ScanOptions",
    "SequenceVariant": "SequenceVariant",
    "SliceThickness": "SliceThickness",
    "SoftwareVersions": "SoftwareVersions",
    "MRAcquisitionType": "MRAcquisitionType",
}
MS_TO_S_FIELDS = {"EchoTime", "RepetitionTime", "InversionTime"}
_KNOWN_EXTS = (".nii.gz", ".nii", ".pt")


# --- Spine filtering (unchanged) -------------------------------------------- #
def get_spine_study_uids(reports_dir: str) -> set:
    """study_uids whose batch reports mention spine keywords."""
    spine_pattern = r"thoracic|lumbar|lumbosacral|sacrum|sacral|coccyx|coccygeal|total spine"
    report_columns = ["report", "findings", "impression"]
    spine_uids = set()
    for report_file in sorted(glob.glob(os.path.join(reports_dir, "batch*_reports.csv"))):
        df = pd.read_csv(report_file, sep=",", encoding="utf-8-sig", on_bad_lines="skip")
        cols = [c for c in report_columns if c in df.columns]
        mask = df[cols].astype(str).apply(lambda col: col.str.contains(spine_pattern, case=False, regex=True)).any(axis=1)
        spine_uids.update(df.loc[mask, "study_uid"].tolist())
    return spine_uids


def get_study_uid_and_series_from_path(filepath: str) -> tuple:
    """`.../batch08/A23XOT436O/img/A23XOT436O_t1w-raw-sag.nii.gz` -> ('A23XOT436O', 't1w-raw-sag')."""
    parts = filepath.split(os.sep)
    study_uid = next((parts[i - 1] for i, p in enumerate(parts) if p == "img" and i > 0), None)
    basename = os.path.basename(filepath)
    series_id = None
    if study_uid and basename.startswith(study_uid + "_"):
        series_id = basename[len(study_uid) + 1 :]
        for ext in (".nii.gz", ".nii"):
            if series_id.endswith(ext):
                series_id = series_id[: -len(ext)]
                break
    return study_uid, series_id


def filter_spine_studies(files: list, spine_uids: set) -> tuple:
    """Returns (kept, excluded)."""
    kept, excluded = [], []
    for f in files:
        study_uid, _ = get_study_uid_and_series_from_path(f)
        (excluded if study_uid and study_uid in spine_uids else kept).append(f)
    return kept, excluded


# --- Metadata ingestion ----------------------------------------------------- #
def _clean_age(raw):
    """'034Y' -> 34, NaN/'' -> None."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    m = re.search(r"\d+", str(raw))
    return int(m.group()) if m else None


def build_metadata_maps(metadata_dir: str, batch: str = None):
    """Read batch*_metadata.csv (or only <batch>_metadata.csv) -> (study_to_patient, study_demo, series_params)."""
    study_to_patient, study_demo, series_params = {}, {}, {}
    csv_files = sorted(glob.glob(os.path.join(metadata_dir, f"{batch or 'batch*'}_metadata.csv")))
    if not csv_files:
        logger.warning(f"No metadata CSVs found under {metadata_dir}")

    for csv in csv_files:
        df = pd.read_csv(csv, dtype=str, sep=None, engine="python", encoding="utf-8-sig", on_bad_lines="skip")
        df.columns = [c.strip() for c in df.columns]
        for _, r in df.iterrows():
            study, patient, series = r.get(STUDY_COL), r.get(PATIENT_COL), r.get(SERIES_COL)
            if pd.isna(study) or pd.isna(patient):
                continue
            study_to_patient.setdefault(study, patient)
            study_demo.setdefault(
                study,
                {
                    "age": _clean_age(r.get(AGE_COL)),
                    "sex": (r.get(SEX_COL) if pd.notna(r.get(SEX_COL)) else None),
                },
            )
            if pd.notna(series):
                series_params[(study, series)] = {c: r[c] for c in PARAM_COLS if c in df.columns and pd.notna(r[c])}
    return study_to_patient, study_demo, series_params


def build_study_groups(labels_csv: str) -> dict:
    """study_uid -> ';'-joined positive pathology labels (column order kept), or NO_FINDING."""
    if not os.path.exists(labels_csv):
        logger.warning(f"No pathology labels at {labels_csv}; group will be empty.")
        return {}
    df = pd.read_csv(labels_csv, encoding="utf-8-sig").drop_duplicates(STUDY_COL).set_index(STUDY_COL)
    pos = df.fillna(0).astype(int).astype(bool)
    return pos.apply(lambda r: ";".join(r.index[r]) or NO_FINDING, axis=1).to_dict()


def build_sidecar_dict(params: dict) -> dict:
    """Raw CSV record + BIDS-named aliases so mri_info.tsv gets populated."""
    sidecar = dict(params)
    for bids_field, csv_col in BIDS_ALIASES.items():
        if params.get(csv_col) is not None:
            value = params[csv_col]
            if bids_field in MS_TO_S_FIELDS:
                try:
                    value = float(value) / 1000.0
                except (TypeError, ValueError):
                    pass
            sidecar[bids_field] = value
    return sidecar


def write_demographics_csv(path: str, study_to_patient: dict, study_demo: dict, study_group: dict = None) -> None:
    """One row per (patient, study=session); group = session-level pathology labels."""
    study_group = study_group or {}
    rows = [
        {
            "participant_id": patient,
            "session_id": study,
            "age": study_demo.get(study, {}).get("age"),
            "sex": study_demo.get(study, {}).get("sex"),
            "group": study_group.get(study, ""),
        }
        for study, patient in study_to_patient.items()
    ]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # participant_id first so find_columns() can't grab session_id for it.
    pd.DataFrame(rows, columns=["participant_id", "session_id", "age", "sex", "group"]).to_csv(path, index=False)


def restore_source_old_path(target_dir: str, source_files: list, img_source_dir: str) -> None:
    """Rewrite mapping.tsv's `old_path` from the reorganized `{patient}/{study}/img/...`
    back to the true source-relative `mri/batchXX/{study}/img/...`, recovered from the
    original source paths. Adds `study_uid` for convenience. Runs outside the util.
    """
    mapping_path = os.path.join(target_dir, "mapping.tsv")
    if not os.path.exists(mapping_path):
        return

    # study_uid -> source path relative to source root (i.e. mri/batchXX/{study}/img/{file})
    src_root = os.path.dirname(img_source_dir)  # source_dir, so rel paths keep the leading "mri/"
    study_to_relpath = {}
    for sp in source_files:
        study, _ = get_study_uid_and_series_from_path(sp)
        if study:
            study_to_relpath[study] = os.path.relpath(sp, src_root)

    df = pd.read_csv(mapping_path, sep="\t")

    def to_source(reorg_old_path):
        study, _ = get_study_uid_and_series_from_path(reorg_old_path)
        src_rel = study_to_relpath.get(study)
        if src_rel is None:
            return reorg_old_path  # leave untouched if we can't resolve the batch
        # swap in the actual filename (same basename, study/series preserved)
        return os.path.join(os.path.dirname(src_rel), os.path.basename(reorg_old_path))

    df["old_path"] = df["old_path"].map(to_source)
    df.to_csv(mapping_path, sep="\t", index=False)
    logger.info(f"Rewrote old_path in {mapping_path} to source-relative layout.")


# --- Reorganize target into {patient}/{study}/img + write sidecars ---------- #
def _split_known_ext(filename: str) -> tuple:
    for ext in _KNOWN_EXTS:
        if filename.endswith(ext):
            return filename[: -len(ext)], ext
    return None, None


def reorganize_to_patient_session(target_dir, sidecar_root, study_to_patient, series_params) -> None:
    """Move target/batchXX/{study}/img/{file} -> target/{patient}/{study}/img/{file} (filename
    unchanged) and write a JSON sidecar mirroring the new target path under sidecar_root, where
    get_json_path_for_image() looks given source_dir=sidecar_root, target_dir=target_dir.
    Studies with no patient mapping are left exactly where they are (in batchXX/).
    """
    # Snapshot before mutating the tree.
    image_files = [
        os.path.join(root, f)
        for root, _, files in os.walk(target_dir)
        if os.path.basename(root) == "img"
        for f in files
        if _split_known_ext(f)[0] is not None
    ]

    moved = unmatched = 0
    for src in image_files:
        f = os.path.basename(src)
        base, ext = _split_known_ext(f)
        study = os.path.basename(os.path.dirname(os.path.dirname(src)))  # .../{study}/img/file
        patient = study_to_patient.get(study)

        if patient is None:
            unmatched += 1  # no patient row in metadata -> leave in place
            continue

        new_img = os.path.join(target_dir, str(patient), study, "img", f)
        os.makedirs(os.path.dirname(new_img), exist_ok=True)
        shutil.move(src, new_img)
        moved += 1

        side = new_img.replace(target_dir, sidecar_root, 1)[: -len(ext)] + ".json"
        os.makedirs(os.path.dirname(side), exist_ok=True)
        series = base[len(study) + 1 :] if base.startswith(study + "_") else base
        with open(side, "w", encoding="utf-8") as fh:
            json.dump(build_sidecar_dict(series_params.get((study, series), {})), fh, indent=2)

    # Remove emptied batch* dirs. os.walk(topdown=False) is already deepest-first;
    # do NOT sort() it or the bottom-up order is lost and parents never get removed.
    for root, _, _ in os.walk(target_dir, topdown=False):
        if root != target_dir and os.path.isdir(root) and not os.listdir(root):
            try:
                os.rmdir(root)
            except OSError:
                pass

    logger.info(f"Reorganized {moved} images into patient/study; left {unmatched} unmatched in place (no patient row).")


# --- Entry points ----------------------------------------------------------- #
def main(
    path: str = get_source_path(),
    subdir: str = "MR-RATE",
    processes=12,
    bidsify=False,
    save_dset_metadata=False,
    save_as_tensor=False,
):
    saving_config = get_FOMO300K_saving_config(
        save_as_tensor=save_as_tensor,
        save_dset_metadata=save_dset_metadata,
        bidsify=bidsify,
    )
    process(
        saving_config=saving_config,
        preprocessing_config=get_noresampling_preprocessing_config(),
        path=path,
        subdir=subdir,
        processes=processes,
    )


def process(
    saving_config,
    preprocessing_config,
    path: str = get_source_path(),
    subdir: str = "MR-RATE",
    processes=12,
    task_name: str = "PT072_MR_RATE",
    batch: str = None,  # e.g. "batch00" -> only scan that batch (for testing)
):
    dataset_config = DatasetConfig(
        task_name=task_name,
        n_classes=1,
        n_modalities=1,
        in_extensions=[".nii.gz"],
        split=None,
        patterns_exclusion=["seg"],
        patterns_DWI=[],
        patterns_PET=[],
        patterns_perfusion=[],
        patterns_m0=[],
        # One regex, two groups: group(1)=patient_uid (subject), group(2)=study_uid (session).
        patterns_bidsify=[r"[/\\](\d+)[/\\]([A-Za-z0-9]+)[/\\]img[/\\]"],
        df_columns=["participant_id", "session_id", "age", "sex", "group"],
    )

    source_dir = os.path.join(path, subdir)
    target_dir = os.path.join(get_data_path(), dataset_config.task_name)
    prepare_target_dir(target_dir, saving_config.save_as_tensor)

    # Spine studies to drop (from reports).
    spine_uids = get_spine_study_uids(os.path.join(source_dir, "reports"))
    logger.info(f"Found {len(spine_uids)} spine-related studies to exclude from reports.")

    # NOTE: localizer filtering via is_localizer found 0 hits in MR-RATE metadata, so it is not applied.

    img_source_dir = os.path.join(source_dir, "mri")
    # Only the scan root changes with `batch`; img_source_dir stays mri/ so output paths keep batchXX/.
    scan_dir = os.path.join(img_source_dir, batch) if batch else img_source_dir
    files_standard, files_DWI, files_PET, files_Perf, files_excluded = recursive_find_and_group_files(
        scan_dir,
        extensions=dataset_config.in_extensions,
        patterns_dwi=dataset_config.patterns_DWI,
        patterns_pet=dataset_config.patterns_PET,
        patterns_perfusion=dataset_config.patterns_perfusion,
        patterns_exclusion=dataset_config.patterns_exclusion,
        processes=processes,
    )

    files_standard, spine_excluded = filter_spine_studies(files_standard, spine_uids)
    files_excluded = files_excluded + spine_excluded
    logger.info(f"Excluded {len(spine_excluded)} files from spine studies.")
    logger.info(f"Total files to process: {len(files_standard)}")

    files_standard_out = get_image_output_paths(files_standard, img_source_dir, target_dir, dataset_config.in_extensions)

    multiprocess_mri_dwi_pet_perf_cases(
        files_standard=files_standard,
        files_standard_out=files_standard_out,
        files_DWI=[],
        bvals_DWI=[],
        bvecs_DWI=[],
        files_DWI_out=[],
        files_PET=[],
        files_PET_out=[],
        files_Perf=[],
        files_Perf_out=[],
        patterns_m0=[],
        preprocessing_config=preprocessing_config,
        saving_config=saving_config,
        processes=processes,
        strict=False,
    )

    if saving_config.bidsify or saving_config.save_dset_metadata:
        study_to_patient, study_demo, series_params = build_metadata_maps(os.path.join(source_dir, "metadata"), batch)
        logger.info(f"Loaded metadata for {len(study_to_patient)} studies ({len(set(study_to_patient.values()))} patients).")

        study_group = build_study_groups(os.path.join(source_dir, LABELS_REL))
        logger.info(f"Loaded pathology groups for {len(study_group)} studies.")

        sidecar_root = os.path.join(get_data_path(), dataset_config.task_name + "_sidecars")
        os.makedirs(sidecar_root, exist_ok=True)
        reorganize_to_patient_session(target_dir, sidecar_root, study_to_patient, series_params)

        demographics_csv_path = os.path.join(sidecar_root, "_demographics.csv")
        write_demographics_csv(demographics_csv_path, study_to_patient, study_demo, study_group)

        processed_files = recursive_find_files(target_dir, extensions=dataset_config.in_extensions + [".pt"])
        expanded_df, subjects_df, mri_info_df = extract_demographics(
            processed_files=processed_files,
            demographics_csv_path=demographics_csv_path,
            columns_to_keep=dataset_config.df_columns,
            custom_patterns=dataset_config.patterns_bidsify,
            source_dir=sidecar_root,  # sidecars mirror the target layout
            target_dir=target_dir,
        )

    if saving_config.bidsify:
        subjects_df.to_csv(os.path.join(target_dir, "participants.tsv"), sep="\t", index=False)
        rename_files_with_mapping(target_dir=target_dir, expanded_df=expanded_df)
        restore_source_old_path(target_dir, files_standard, img_source_dir)

    if saving_config.bidsify or saving_config.save_dset_metadata:
        mri_info_df.to_csv(os.path.join(target_dir, "mri_info.tsv"), sep="\t", index=False)
        # Sidecars are fully consumed by extract_demographics -> drop the intermediate tree.
        shutil.rmtree(sidecar_root, ignore_errors=True)

    postprocess_standard_dataset(
        dataset_config=dataset_config,
        preprocessing_config=preprocessing_config,
        saving_config=saving_config,
        target_dir=target_dir,
        source_files_standard=files_standard,
        source_files_DWI=[],
        source_files_PET=[],
        source_files_Perf=[],
        source_files_excluded=files_excluded,
        processes=processes,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    args = asparagus_parser.parse_args()
    main(
        processes=args.num_workers,
        bidsify=args.bidsify,
        save_dset_metadata=args.save_dset_metadata,
        save_as_tensor=args.save_as_tensor,
    )
