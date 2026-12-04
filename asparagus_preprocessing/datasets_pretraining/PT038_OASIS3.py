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
from asparagus_preprocessing.utils.metadata_generation import postprocess_standard_dataset
from asparagus_preprocessing.utils.mp import multiprocess_mri_dwi_pet_perf_cases
from asparagus_preprocessing.utils.parser import asparagus_parser
from asparagus_preprocessing.utils.path import get_image_output_paths, prepare_target_dir


def main(
    path: str = get_source_path(),
    subdir: str = "OASIS3",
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
    preprocessing_config = get_noresampling_preprocessing_config()

    process(
        saving_config=saving_config,
        preprocessing_config=preprocessing_config,
        path=path,
        subdir=subdir,
        processes=processes,
    )


def process(
    saving_config,
    preprocessing_config,
    path: str = get_source_path(),
    subdir: str = "OASIS3",
    processes=12,
    task_name: str = "PT038_OASIS3",
):
    dataset_config = DatasetConfig(
        task_name=task_name,
        n_classes=1,
        n_modalities=1,
        in_extensions=[".nii.gz"],
        split=None,
        patterns_exclusion=["bold", "_CT_", "fmap", "task-rest", "part-phase"],
        patterns_DWI=["dwi"],
        patterns_PET=["pet"],
        patterns_perfusion=["asl"],
        patterns_m0=[],
        patterns_bidsify=[r"(OAS3\d{4}).*_(d\d{4})"],
        df_columns=["participant_id", "session_id", "sex", "age", "group"],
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
        raw_demographics_path = os.path.join(
            source_dir,
            "OASIS3_data_files",
            "scans",
            "UDSd1-Form_D1__Clinician_Diagnosis___Cognitive_Status_and_Dementia",
            "resources",
            "csv",
            "files",
            "OASIS3_UDSd1_diagnoses.csv",
        )
        df = pd.read_csv(raw_demographics_path)
        df = df.rename(
            columns={
                "OASISID": "participant_id",
                "age at visit": "age",
            }
        )

        # OAS30001_UDSd1_d0000 -> d0000   (UDSd1 has only 1 digit, so it won't match)
        df["session_id"] = df["OASIS_session_label"].str.extract(r"(d\d{4})$")
        DX_COLUMNS = {
            "PROBAD": ("Probable AD", "PROBADIF"),
            "POSSAD": ("Possible AD", "POSSADIF"),
            "DLB": ("Lewy body", "DLBIF"),
            "VASC": ("Vascular", "VASCIF"),
            "VASCPS": ("Vascular (possible)", "VASCPSIF"),
            "ALCDEM": ("Alcohol-related", "ALCDEMIF"),
            "DEMUN": ("Undetermined etiology", "DEMUNIF"),
            "FTD": ("FTD", "FTDIF"),
            "PPAPH": ("PPA", "PPAPHIF"),
            "PNAPH": ("Nonfluent aphasia", None),
            "SEMDEMAN": ("Semantic dementia", None),
            "SEMDEMAG": ("Semantic dementia (agnostic)", None),
            "PPAOTHR": ("PPA (other)", None),
            "PSP": ("PSP", "PSPIF"),
            "CORT": ("Corticobasal", "CORTIF"),
            "HUNT": ("Huntington", "HUNTIF"),
            "PRION": ("Prion", "PRIONIF"),
            "MEDS": ("Medication-induced", "MEDSIF"),
            "DYSILL": ("Systemic illness", "DYSILLIF"),
            "DEP": ("Depression", "DEPIF"),
            "OTHPSY": ("Other psychiatric", "OTHPSYIF"),
            "DOWNS": ("Down syndrome", "DOWNSIF"),
            "PARK": ("Parkinson", "PARKIF"),
            "STROKE": ("Stroke", "STROKIF"),
            "HYCEPH": ("Hydrocephalus", "HYCEPHIF"),
            "BRNINJ": ("TBI", "BRNINJIF"),
            "NEOP": ("CNS neoplasm", "NEOPIF"),
            "COGOTH": ("Cognitive impairment, other cause", "COGOTHIF"),
            "COGOTH2": ("Cognitive impairment, other cause", "COGOTH2F"),
            "COGOTH3": ("Cognitive impairment, other cause", "COGOTH3F"),
        }

        def _is(v, target=1):
            return pd.notna(v) and int(v) == target

        def build_group(row):
            if _is(row.get("NORMCOG")):
                return "Cognitively normal"

            primary, contributing = [], []
            for present_col, (label, if_col) in DX_COLUMNS.items():
                if not _is(row.get(present_col)):
                    continue
                if if_col is not None and _is(row.get(if_col), 2):
                    contributing.append(label)
                else:
                    primary.append(label)

            primary = list(dict.fromkeys(primary))  # drop dup labels, keep order
            contributing = list(dict.fromkeys(contributing))

            if primary or contributing:
                out = " and ".join(primary) if primary else "Unspecified primary"
                if contributing:
                    out += f" (with contributing: {', '.join(contributing)})"
                return out

            if _is(row.get("DEMENTED")):
                return "Dementia (unspecified)"
            if _is(row.get("IMPNOMCI")):
                return "Impaired, not MCI"
            if any(_is(row.get(c)) for c in ("MCIAMEM", "MCIAPLUS", "MCINON1", "MCINON2")):
                return "MCI"
            return "Unknown"

        import re

        def _build_mri_aligned_demographics(df, processed_files):
            """One row per MRI session: nearest clinical visit, age adjusted to the scan day."""
            df = df.copy()
            df["_day"] = pd.to_numeric(df["session_id"].str.extract(r"d(\d+)")[0], errors="coerce")

            # collect (subject, mri_day) from the processed file paths
            pat = re.compile(r"(OAS3\d{4}).*?d(\d{4})")
            mri_sessions = {}
            for f in processed_files:
                m = pat.search(f)
                if m:
                    mri_sessions.setdefault(m.group(1), set()).add(int(m.group(2)))

            rows = []
            for subj, days in mri_sessions.items():
                subj_df = df[(df["participant_id"] == subj) & df["_day"].notna()]
                if subj_df.empty:
                    continue  # no datable visit -> leave without demographics
                for mri_day in days:
                    nearest = subj_df.iloc[(subj_df["_day"] - mri_day).abs().argmin()]
                    age = nearest["age"]
                    if pd.notna(age):
                        age = round(float(age) + (mri_day - nearest["_day"]) / 365.25, 2)
                    rows.append(
                        {
                            "participant_id": subj,
                            "session_id": f"d{mri_day:04d}",  # now equals the MR day -> exact match
                            "group": nearest["group"],
                            "sex": nearest["sex"],
                            "age": age,
                        }
                    )
            return pd.DataFrame(rows, columns=["participant_id", "session_id", "group", "sex", "age"])

        df["group"] = df.apply(build_group, axis=1)

        demo_path = os.path.join(
            source_dir,
            "OASIS3_data_files",
            "scans",
            "demo-demographics",
            "resources",
            "csv",
            "files",
            "OASIS3_demographics.csv",
        )

        sex = pd.read_csv(demo_path, usecols=["OASISID", "GENDER"])
        sex["sex"] = pd.to_numeric(sex["GENDER"], errors="coerce").map({1: "Male", 2: "Female"})
        sex = sex.rename(columns={"OASISID": "participant_id"}).drop_duplicates(subset="participant_id")[
            ["participant_id", "sex"]
        ]

        df = df.merge(sex, on="participant_id", how="left")
        df = df[["participant_id", "session_id", "group", "sex", "age"]]

        processed_files = recursive_find_files(target_dir, extensions=dataset_config.in_extensions + [".pt"])

        # align demographics to MRI sessions (nearest visit + age corrected to scan day)
        df = _build_mri_aligned_demographics(df, processed_files)

        demographics_csv_path = os.path.join(target_dir, "_demographics_tmp.csv")
        df.to_csv(demographics_csv_path, index=False)

        expanded_df, subjects_df, mri_info_df = extract_demographics(
            processed_files=processed_files,
            demographics_csv_path=demographics_csv_path,
            columns_to_keep=dataset_config.df_columns,
            custom_patterns=dataset_config.patterns_bidsify,
            source_dir=source_dir,
            target_dir=target_dir,
        )

        os.remove(demographics_csv_path)

    if saving_config.bidsify:
        subjects_df.to_csv(os.path.join(target_dir, "participants.tsv"), sep="\t", index=False)

        rename_files_with_mapping(
            target_dir=target_dir,
            expanded_df=expanded_df,
        )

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
