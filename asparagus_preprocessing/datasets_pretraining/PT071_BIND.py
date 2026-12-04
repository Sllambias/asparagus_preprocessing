import glob
import logging
import os
import pandas as pd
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
from asparagus_preprocessing.utils.detect import get_bvals_and_bvecs_v1, recursive_find_and_group_files, recursive_find_files
from asparagus_preprocessing.utils.metadata_generation import (
    postprocess_standard_dataset,
)
from asparagus_preprocessing.utils.mp import multiprocess_mri_dwi_pet_perf_cases
from asparagus_preprocessing.utils.parser import asparagus_parser
from asparagus_preprocessing.utils.path import get_image_output_paths, prepare_target_dir

logger = logging.getLogger(__name__)


def _compute_age(dob, study_date):
    dob = pd.to_datetime(dob, errors="coerce")
    sd = pd.to_datetime(study_date, errors="coerce")
    if pd.isna(dob) or pd.isna(sd):
        return None
    return int((sd - dob).days // 365.25)


def build_bind_demographics(bind_root: str) -> pd.DataFrame:
    """One row per (patient, session) across all sites: participant_id, session_id, age, sex, group.
    age: use the `age` column when present, else compute from DOB/StudyDate. group: General Name(s)
    from the imaging-findings CSV, '; '-joined per session."""
    demo_frames, group_map = [], {}

    for clin in sorted(glob.glob(os.path.join(bind_root, "*", "Clinical"))):
        site = os.path.basename(os.path.dirname(clin))  # e.g. I0001, I0004

        d = pd.read_csv(os.path.join(clin, f"{site}_demographics.csv"), dtype=str)
        d.columns = [c.strip() for c in d.columns]
        computed = [_compute_age(a, b) for a, b in zip(d["ShiftedDateOfBirth"], d["ShiftedStudyDate"])]
        if "age" in d.columns:
            given = d["age"].str.strip().replace("", None)
            age = [g if pd.notna(g) else c for g, c in zip(given, computed)]
        else:
            age = computed
        demo_frames.append(
            pd.DataFrame(
                {
                    "participant_id": d["bdsp_patient_id"],
                    "session_id": d["Session_id"],
                    "age": age,
                    "sex": d.get("Sex"),
                }
            )
        )

        f = pd.read_csv(os.path.join(clin, f"{site}_imaging_findings_De-id.csv"), dtype=str)
        f.columns = [c.strip() for c in f.columns]
        pid = "BDSPPatientID" if "BDSPPatientID" in f.columns else "bdsp_patient_id"
        f = f.dropna(subset=["General Name"])
        for (p, s), names in f.groupby([pid, "Session_id"])["General Name"]:
            group_map[(p, s)] = "; ".join(dict.fromkeys(names.astype(str)))

    demo = pd.concat(demo_frames, ignore_index=True).drop_duplicates(["participant_id", "session_id"])
    demo["group"] = [group_map.get((p, s), "") for p, s in zip(demo["participant_id"], demo["session_id"])]
    return demo[["participant_id", "session_id", "age", "sex", "group"]]


def main(
    path: str = get_source_path(),
    subdir: str = "BIND",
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
    subdir: str = "BIND",
    processes=12,
    task_name: str = "PT071_BIND",
):
    dataset_config = DatasetConfig(
        task_name=task_name,
        n_classes=1,
        n_modalities=1,
        in_extensions=[".nii.gz"],
        split=None,
        patterns_exclusion=[
            "Localizer",
            "LOCALIZER",
            "localizer",
            "_Loc",
            "_loc",
            "Scout",
            "part-phase",
            "fMRI",
            "3_PL",
            "_3_PLANE",
            "3_pl",
            "3pl",
            "Calibration",
            "_color",
            "ROI",
            "/CT/",
            "/ct/",
            "SURVEY",
            "survey",
            "Survey",
            "Scanogram",
            "Spine",
            "spine",
            "_cal_",
            "_nav",
            "aahead_scout",
        ],
        patterns_DWI=[
            "dwi",
            "DWI",
            "ADC",
            "TRACE",
            "trace",
            "Diffusion",
            "Trace",
            "_FA",
            "_MD",
            "DTI",
            "dti",
            "Fractional",
            "DIFFUSION",
        ],
        patterns_PET=[
            "pet",
            "_BRAIN_3D_AC_",
        ],
        patterns_perfusion=["perf", "Perfusion", "CBF", "ASL"],
        patterns_m0=["M0", "mzero"],
        patterns_bidsify=[
            r"[/\\]sub-([^/\\]+)[/\\]ses-([^/\\]+)[/\\]",  # BIDS:     .../sub-XYZ/ses-YZY/...
            r"[/\\]Non-BIDS[/\\]([^/\\]+)[/\\]([^/\\]+)[/\\]",  # Non-BIDS: .../Non-BIDS/XYZ/YZY/...
        ],
        df_columns=["participant_id", "session_id", "age", "sex", "group"],
    )

    source_dir = os.path.join(path, subdir)
    target_dir = os.path.join(get_data_path(), dataset_config.task_name)
    prepare_target_dir(target_dir, saving_config.save_as_tensor)

    files_standard, files_DWI, files_PET, files_Perf, files_excluded = recursive_find_and_group_files(
        source_dir,
        extensions=dataset_config.in_extensions,
        patterns_dwi=dataset_config.patterns_DWI,
        patterns_pet=dataset_config.patterns_PET,
        patterns_perfusion=dataset_config.patterns_perfusion,
        patterns_exclusion=dataset_config.patterns_exclusion,
        processes=processes,
    )

    # Load filtered CSVs (removed CT, Spine, etc, scouts, from other json fields not in path)
    # See below commented scripts for how to obtain these csv files (runs for 1+ day!)
    csv_dir = os.path.join(path, "BIND", "scripts")
    df_I0001 = pd.read_csv(os.path.join(csv_dir, "bind_I0001_filtered.csv"))
    df_I0004 = pd.read_csv(os.path.join(csv_dir, "bind_I0004_filtered.csv"))

    # Build allowed sets per site using (PatientID, StudyName, NiftiFile)
    allowed_I0001 = set()
    allowed_I0004 = set()
    for _, row in df_I0001.iterrows():
        allowed_I0001.add((str(row["PatientID"]), str(row["StudyName"]), str(row["NiftiFile"])))
    for _, row in df_I0004.iterrows():
        allowed_I0004.add((str(row["PatientID"]), str(row["StudyName"]), str(row["NiftiFile"])))

    def is_allowed(filepath):
        parts = filepath.replace("\\", "/").split("/")
        nifti = parts[-1]
        try:
            bind_idx = parts.index("BIND")
        except ValueError:
            return True
        remaining = parts[bind_idx + 1 :]
        if len(remaining) < 4:
            return True
        if remaining[1] != "Non-BIDS":
            return True

        site = remaining[0]
        patient_id = remaining[2]
        study_name = remaining[3].lstrip("0")

        if site == "I0001":
            return (patient_id, study_name, nifti) in allowed_I0001
        elif site == "I0004":
            return (patient_id, study_name, nifti) in allowed_I0004
        else:
            return True

    def filter_files(file_list):
        kept = [f for f in file_list if is_allowed(f)]
        not_allowed = [f for f in file_list if not is_allowed(f)]
        files_excluded.extend(not_allowed)
        return kept

    files_standard = filter_files(files_standard)
    files_DWI = filter_files(files_DWI)
    files_PET = filter_files(files_PET)
    files_Perf = filter_files(files_Perf)

    # Move PT modality files to PET
    df_all = pd.concat([df_I0001, df_I0004], ignore_index=True)
    pt_tuples = set()
    for _, row in df_all[df_all["Modality"] == "PT"].iterrows():
        pt_tuples.add((str(row["PatientID"]), str(row["StudyName"]), str(row["NiftiFile"])))

    def is_pt(filepath):
        parts = filepath.replace("\\", "/").split("/")
        nifti = parts[-1]
        try:
            bind_idx = parts.index("BIND")
        except ValueError:
            return False
        remaining = parts[bind_idx + 1 :]
        if len(remaining) < 4:
            return False
        patient_id = remaining[2]
        study_name = remaining[3].lstrip("0")
        return (patient_id, study_name, nifti) in pt_tuples

    pt_from_standard = [f for f in files_standard if is_pt(f)]
    pt_from_dwi = [f for f in files_DWI if is_pt(f)]
    pt_from_perf = [f for f in files_Perf if is_pt(f)]

    pt_set = set(pt_from_standard + pt_from_dwi + pt_from_perf)
    files_standard = [f for f in files_standard if f not in pt_set]
    files_DWI = [f for f in files_DWI if f not in pt_set]
    files_Perf = [f for f in files_Perf if f not in pt_set]
    files_PET.extend(pt_set)

    files_standard_out = get_image_output_paths(files_standard, source_dir, target_dir, dataset_config.in_extensions)
    files_DWI_out = get_image_output_paths(files_DWI, source_dir, target_dir, dataset_config.in_extensions)
    files_PET_out = get_image_output_paths(files_PET, source_dir, target_dir, dataset_config.in_extensions)
    files_Perf_out = get_image_output_paths(files_Perf, source_dir, target_dir, dataset_config.in_extensions)
    bvals_DWI, bvecs_DWI = get_bvals_and_bvecs_v1(files_DWI, dataset_config.in_extensions)

    multiprocess_mri_dwi_pet_perf_cases(
        files_standard=files_standard,
        files_standard_out=files_standard_out,
        files_DWI=files_DWI,
        bvals_DWI=bvals_DWI,
        bvecs_DWI=bvecs_DWI,
        files_DWI_out=files_DWI_out,
        files_PET=files_PET,
        files_PET_out=files_PET_out,
        files_Perf=files_Perf,
        files_Perf_out=files_Perf_out,
        patterns_m0=dataset_config.patterns_m0,
        preprocessing_config=preprocessing_config,
        saving_config=saving_config,
        processes=processes,
        strict=False,
    )

    if saving_config.bidsify or saving_config.save_dset_metadata:
        # Subject/session are already in the path (BIDS sub-/ses-, Non-BIDS bare) -> no reorg, no sidecars.
        demo_df = build_bind_demographics(source_dir)  # source_dir = .../BIND
        demographics_csv_path = os.path.join(get_data_path(), dataset_config.task_name + "_demographics.csv")
        demo_df.to_csv(demographics_csv_path, index=False)
        logger.info(f"Built demographics for {len(demo_df)} (patient, session) rows.")

        processed_files = recursive_find_files(target_dir, extensions=dataset_config.in_extensions + [".pt"])
        expanded_df, subjects_df, mri_info_df = extract_demographics(
            processed_files=processed_files,
            demographics_csv_path=demographics_csv_path,
            columns_to_keep=dataset_config.df_columns,
            custom_patterns=dataset_config.patterns_bidsify,
        )

        os.remove(demographics_csv_path)

    if saving_config.bidsify:
        subjects_df.to_csv(os.path.join(target_dir, "participants.tsv"), sep="\t", index=False)
        rename_files_with_mapping(target_dir=target_dir, expanded_df=expanded_df)

    if saving_config.bidsify or saving_config.save_dset_metadata:
        mri_info_df.to_csv(os.path.join(target_dir, "mri_info.tsv"), sep="\t", index=False)

    postprocess_standard_dataset(
        dataset_config=dataset_config,
        preprocessing_config=preprocessing_config,
        saving_config=saving_config,
        target_dir=target_dir,
        source_files_standard=files_standard,
        source_files_DWI=files_DWI,
        source_files_PET=files_PET,
        source_files_Perf=files_Perf,
        source_files_excluded=files_excluded,
        processes=processes,
    )


if __name__ == "__main__":
    args = asparagus_parser.parse_args()
    main(
        processes=args.num_workers,
        bidsify=args.bidsify,
        save_dset_metadata=args.save_dset_metadata,
        save_as_tensor=args.save_as_tensor,
    )


#####################################################################
# Script to get metadata from the two sites, to use for filtering
#####################################################################
# import subprocess, os, json, csv
# base_path = "/projects/zcr545_shared_datasets/data/public_datasets/BIND"
# MODALITIES = {"MR","CT","PT","PET","SR","US","CR","DX","NM","OT","SC"}
# HEADERS = ["PatientID","StudyName","Modality","FolderName","NiftiFile","BodyPart",
#           "BidsGuess","StudyDescription","SeriesDescription","SequenceVariant",
#           "SequenceName","ScanOptions"]
#
# def get(d, k):
#    v = d.get(k, "")
#    return ", ".join(str(x) for x in v) if isinstance(v, list) else str(v)
#
# for site in ["I0004", "I0001"]:
#    non_bids = os.path.join(base_path, site, "Non-BIDS")
#    niis = sorted(subprocess.run(
#        ["find", non_bids, "-name", "*.nii.gz", "-type", "f"],
#        capture_output=True, text=True
#    ).stdout.strip().split("\n"))
#
#    rows = []
#    for p in niis:
#        if not p: continue
#        parts = os.path.relpath(os.path.dirname(p), non_bids).split(os.sep)
#        jd = {}
#        jf = p.replace(".nii.gz", ".json")
#        if os.path.exists(jf):
#            try: jd = json.load(open(jf))
#            except Exception: pass
#        bg = jd.get("BidsGuess", [])
#        rows.append([
#            parts[0] if len(parts) > 0 else "",
#            parts[1] if len(parts) > 1 else "",
#            get(jd, "Modality") or next((x for x in parts if x.upper() in MODALITIES), ""),
#            parts[-1],
#            os.path.basename(p),
#            get(jd, "BodyPartExamined"),
#            str(bg[1]) if isinstance(bg, list) and len(bg) > 1 else "",
#            get(jd, "StudyDescription"),
#            get(jd, "SeriesDescription"),
#            get(jd, "SequenceVariant"),
#            get(jd, "SequenceName"),
#            get(jd, "ScanOptions"),
#        ])
#
#    with open(f"bind_{site}.csv", "w", newline="") as f:
#        w = csv.writer(f)
#        w.writerow(HEADERS)
#        w.writerows(rows)
#    print(f"Site {site}: Written {len(rows)} rows to bind_{site}.csv")

#####################################################################
# Script to filter the two sites with metadata not in file path
#####################################################################
# import pandas as pd
#
# def filter_data(data):
#    # Modality filter
#    exclude_modalities = {"CT", "OT", "NM", "SC", "CR", "DX", "US"}
#    mask = data["Modality"].isin(exclude_modalities)
#
#    # Combined pattern for BidsGuess, FolderName, NiftiFile, SeriesDescription
#    exclude_pattern = (
#        r"localizer|_loc|scout|calibration|_cal_|"
#        r"_3pl_|_3_plane|3_pl|3pl|_nav|roi|fmri|spine|"
#        r"scanogram|_color|survey|part-phase|image_ph"
#    )
#    for col in ["BidsGuess", "FolderName", "NiftiFile", "SeriesDescription"]:
#        if col in data.columns:
#            mask |= data[col].str.contains(exclude_pattern, case=False, na=False)
#
#    # CT in BidsGuess
#    mask |= data["BidsGuess"].str.contains("CT", na=False)
#
#    # CT/spine/body in StudyDescription (single pass)
#    study_pattern = r"CT HEAD|PET/CT| CT |spine|body"
#    mask |= data["StudyDescription"].str.contains(study_pattern, case=False, na=False)
#
#    return data[~mask]
#
# for site in ["I0001", "I0004"]:
#    data = pd.read_csv(f"bind_{site}.csv")
#    filter_data(data).to_csv(f"bind_{site}_filtered.csv", index=False)
