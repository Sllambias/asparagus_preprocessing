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
    subdir: str = "ADNI_NIFTI/ADNI_2025",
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
    subdir: str = "ADNI_NIFTI/ADNI_2025",
    processes=12,
    task_name: str = "PT042_ADNI",
):
    dataset_config = DatasetConfig(
        task_name=task_name,
        n_classes=1,
        n_modalities=1,
        in_extensions=[".nii", ".nii.gz"],
        split=None,
        patterns_exclusion=[
            "Calibration",
            "calibration",
            "SURVEY",
            "Survey",
            "fMRI",
            "fmri",
            "localizer",
            "Localizer",
            "LOCALIZER",
            "Phantom",
            "Scout",
            "SCOUT",
            "scout",
            "ASSET",
            "3Plane_Loc",
            "fcMRI",
            "_LOC_",
            "3_PL_LOC",
            "MoCoSeries",
            "SURV_NOPATCH",
            "Eddy_current_corrected_image",
            "EPI_current_corrected_image",
            "3-pl_",
            "3_Plane_Loc",
            "Cal_",
            "3_PLANE",
            "B-LOC",
            "3pl_loc_",
        ],
        patterns_DWI=["DTI", "dMRI", "DWI", "DIFFUS", "ADC_S6_1", "advdiff", "TRACEW", "diffusion"],
        patterns_PET=[
            "PET",
            "FLORTAUCIPIR",
            "Flortaucipir",
            "florbetapir",
            "florbetaben",
            "Florbetaben",
            "AV1451",
            "AV-1451",
            "AV45",
            "AV-45",
            "_AC",
            "FDG",
            "Tau",
            "FBB",
            "PIB",
            "Amyloid",
            "Brain_F18",
            "TAU",
            "BRAIN_ADNI",
            "ADNI_Static_Brain__6x5_",
            "ADNISTATIC",
            "3D_Brain",
            "[BR-DY_CTAC]_Brain_Dynamic",
            "Florbetapir",
            "AV_1451",
            "FBP",
            "av1451",
            "[DY_CTAC]_Brain",
            "NAV_4694",
            "Dyn_ADNI-GO",
            "ADNI_STATIC_BRAIN",
            "Brain_LM",
            "ADNI4_PI-2620",
            "ADNI_BRAIN",
            "ADNI_static_brain",
            "ADNIStaticBrain",
            "BRAIN-PASS2",
            "ADNIstaticBrain",
            "FLORBETAPIR",
            "M62",
            "Iterative_",
            "BR-DY_CTAC",
            "ADNI_GO_PRIMARY",
            "C11_Brain",
            "Brain_4i24s_",
            "3D-RAMLA",
            "ADNI_C11_Static_Brain",
            "ADNI_STATIC_6X5",
            "adni_brain",
            "MK6240",
            "MK-6240",
            "NAV-4694",
            "ADNIBRAIN",
            "adni_static_brain_",
            "ADNI_static__6x5_",
            "ADNISTUDY6X5",
            "ADNISTUDY6X5",
            "ADNI_C-11_Static_Brain",
            "_NAV_",
            "_fdg_",
            "3D_BRAIN",
            "Diffusion",
            "ADNI_EMISSION__6X5__S431",
            "BRAIN-ADNI",
            "ADNIStaciBrain6x5",
            "ADNI_Static_BRAIN",
            "ADNIStaciBrain6x5",
            "ADNI_Brain",
        ],
        patterns_perfusion=["ASL", "PASL", "Perfusion_Weighted", "M0", "pcasl", "CBF", "cbf"],
        patterns_m0=["M0"],
        patterns_bidsify=[r"/(\d{3}_S_\d+)/[^/]+/(\d{4}-\d{2}-\d{2})"],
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
        raw_demographics_path = os.path.join(source_dir, "..", "..", "ADNI", "ADNI_ALL_4_25_2025.csv")
        df = pd.read_csv(raw_demographics_path)
        df = df.drop(columns=["Image Data ID"])
        df["session_id"] = pd.to_datetime(df["Acq Date"], format="%m/%d/%Y").dt.strftime("%Y-%m-%d")
        df = df.drop(columns=["Visit", "Acq Date"])
        demographics_csv_path = os.path.join(target_dir, "_demographics_tmp.csv")
        df.to_csv(demographics_csv_path, index=False)

        processed_files = recursive_find_files(target_dir, extensions=dataset_config.in_extensions + [".pt"])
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
