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
    subdir: str = "NACC/NACC_NIFTI",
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
    subdir: str = "NACC/NACC_NIFTI",
    processes=12,
    task_name: str = "PT067_NACC",
):
    dataset_config = DatasetConfig(
        task_name=task_name,
        n_classes=1,
        n_modalities=1,
        in_extensions=[".nii.gz"],
        split=None,
        patterns_exclusion=[
            "Pha_Images",
            "fMRI",
            "SCOUT",
            "LOC",
            "Localizer",
            "fmri",
            "Screen_Save_",
            "3Plane_Loc",
            "loc_",
            "calibration",
            "Calibration",
            "localizer",
        ],
        patterns_DWI=[
            "DTI",
            "45dir",
            "ADC",
            "DWI",
            "HARDI",
            "ADRC",
            "b=1000",
            "dti",
            "_diff_",
            "dwi",
            "DIFFUSION",
            "_ep2d",
            "_EPI",
            "_EOI",
            "TRACE",
            "anisotropy",
            "b_=_0",
            "AX_DIF",
            # Below are strings with a .bvec file (so possibly dwi scans)
            "_20131009130917_",
            "_20131002132237_",
            "_20130703160513_",
            "_20120613130440_",
            "_20080205111636_",
            "_20130125095522_",
            "_20081110141458_",
            "_20080211134903_",
            "_20071206153908_",
            "_20070111153011_",
            "_20070517144447_",
            "_20080313160437_",
            "_20070112083644_",
            "_20110420115001_",
            "_20070517154815_",
            "_20070202091311_",
            "_20070110101651_",
            "_20070713073108_",
            "_20070315144738_",
            "_20070621142001_",
            "_20080207130456_",
            "_20100712132214_",
            "_20080609130458_",
            "_20110523151515_",
            "_20070110091539_",
            "_20081106141753_",
            "_20080221145345_",
            "_20130509125838_",
            "_20080929130339_",
            "_20070503070219_",
            "_20090702143739_",
            "_20090316134530_",
            "_20090205142700_",
            "_20090430144720_",
            "_20090706134511_",
            "_20100426144132_",
            "_20070223083249_",
            "_20100602111130_",
            "_20100426135248_",
            "_20090910152029_",
            "_20090622151631_",
            "_20100708140138_",
            "_20091207140031_",
            "_20071220100954_",
            "_20100226093723_",
            "_20100610142105_",
            "_20090409153612_",
            "_20100804111204_",
            "_20100510140809_",
            "_20090709152214_",
            "_20100614143921_",
            "_20090608142025_",
            "_20100107143044_",
            "_20100902152529_",
            "_20100514092154_",
            "_20070823065328_",
            "_20100111135706_",
            "_20090611145122_",
            "_20110406123659_",
            "_20091005144717_",
            "_20090723154158_",
            "_20110316114021_",
            "_20090406150324_",
            "_20081229131434_",
            "_20100212092008_",
            "_20110422131454_",
            "_20110203152854_",
            "_20100902134619_",
            "_20101021153205_",
            "_20100819160902_",
            "_20090921103245_",
            "_20090803145434_",
            "_20110629110924_",
            "_20091015153324_",
            "_20110921110613_",
            "_20110718144235_",
            "_20100715153339_",
            "_20110615121128_",
            "_20120125115540_",
            "_20101007132052_",
            "_20111109115853_",
            "_20100107154432_",
            "_20100312080351_",
            "_20101221084021_",
            "_20080714134915_",
            "_20120125105925_",
            "_20070816155445_",
            "_20100513153840_",
            "_20081103141246_",
            "_20070530103334_",
            "_20140331082907_",
            "_20120802135131_",
            "_20100609075437_",
            "_20110303145028_",
            "_20100527135003_",
            "_20161013140814_",
            "_20100709115840_",
            "_20120503145022_",
            "_20051018100811_",
            "_20161220144105_",
            "_20150715110058_",
            "_20161003095225_",
            "_20131118060000_",
            "_20150302114427_",
            "_20091005153927_",
            "_20110930160359_",
            "_20120113171304_",
            "_20160810081811_",
            "_20150721181546_",
            "_20110520161547_",
            "_20101018140508_",
            "_20111102123720_",
            "_20100720140826_",
            "_20110909103907_",
            "_20120217105911_",
            "_20130430101503_",
            "_20100616113719_",
            "_20100519133511_",
            "_20120405133326_",
            "_20130430141843_",
            "_20111006155442_",
            "_20110323120000_",
            "_20130417120523_",
            "_20130305111226_",
            "_20090729142212_",
            "_20120313101759_",
            "_20110624135559_",
            "_20120809092905_",
            "_20100121124953_",
            "_20120119100950_",
            "_20140126124554_",
            "_20091121145449_",
            "_20100521141144_",
            "_20110526145539_",
            "_20170104101306_",
            "_20110114084744_",
            "_20100811134931_",
            "_20100811134931_",
            "_20090324132237_",
            "_20130514132141_",
            "_20100503132331_",
            "_20170104111326_",
            "_20130103111617_",
            "_20100301193106_",
            "_20110712083426_",
            "_20101214135246_",
            "_20110218102916_",
            "_20130115103752_",
            "_20100930151915_",
            "_20161018103526_",
            "_20120625110512_",
            "_20131120174937_",
            "_20110426143218_",
            "_20060117100700_",
            "_20110309154856_",
            "_20110923124738_",
            "_20110303105312_",
            "_20101104092635_",
            "_20161004111209_",
            "_20111214192149_",
            "_20120209132459_",
            "_20110217103240_",
            "_20151001082360_",
            "_20121011140000_",
            "_20161026162200_",
            "_20110620134806_",
            "_20120507133341_",
            "_20201214140154_",
            "_20110627101255_",
            "_20130612114015_",
            "_20130514102255_",
            "_20201209082128_",
            "_20110318082448_",
            "_20130603104700_",
            "_20101124143020_",
            "_20070514130828_",
            "_20110623132243_",
            "_20121010120118_",
            "_20110706103414_",
            "_20110202135120_",
            "_20120119122450_",
            "_20130219122503_",
            "_20111014102220_",
            "_20120415102036_",
            "_20121114142514_",
            "_20130919080648_",
            "_20090508143051_",
            "_20100420102124_",
            "_20101015110228_",
            "_20110907140434_",
            "_20170328122950_",
            "_20120424112036_",
            "_20130416113502_",
            "_20130220135952_",
            "_20100719140243_",
            "_20110209110837_",
            "_20161021141515_",
            "_20161020140510_",
            "_20111117101543_",
            "_20121113135010_",
            "_20120513082019_",
            "_20100526083017_",
            "_20100921133637_",
            "_20130313160000_",
            "_20161013111857_",
            "_20090730093842_",
            "_20111129114544_",
            "_20110509130000_",
            "_20100728143309_",
            "_20120705115221_",
            "_20180426000000_",
            "_20100525111245_",
            "_20120308092456_",
            "_20100330200000_",
            "_20121220125134_",
            "_20150723124255_",
            "_20110124072456_",
            "_20201116100111_",
            "_20110211134428_",
            "_20110930114515_",
            "_20130221140504_",
            "_20170105131438_",
            "_20060214103323_",
            "_20160921162536_",
            "_20090924133113_",
            "_20121108135628_",
            "_20120413140907_",
            "_20130606113031_",
            "_20130613120215_",
            "_20100625110005_",
            "_20130530103533_",
            "_20171004121815_",
            "_20100330105040_",
            "_20161109150843_",
            "_20100802141222_",
            "_20111024122917_",
            "_20100401093847_",
            "_20100329130720_",
            "_20110330071543_",
            "_20130410125844_",
            "_20090429084324_",
            "_20120118133944_",
            "_20090608170759_",
            "_20210203120000_",
            "_20100517142717_",
            "_20120201134611_",
            "_20120517135126_",
            "_20130502100428_",
            "_20110825115814_",
            "_20161121121815_",
            "_20161110140444_",
            "_20110221145917_",
            "_20100611132459_",
            "_20110909134327_",
            "_20120712131813_",
            "_20160803111232_",
            "_20100511100532_",
            "_20110520101010_",
            "_20101113134107_",
            "_20161103141259_",
            "_20120127095830_",
            "_20111106072432_",
            "_20110323113534_",
            "_20110207145732_",
            "_20100401140210_",
        ],
        patterns_PET=[],
        patterns_perfusion=[],
        patterns_m0=[],
        patterns_bidsify=[
            # 1. subject + compact date in a single token: 1018_NACC022572_20180522
            r"(NACC\d{6})_(\d{8})(?!\d)",
            # 2. subject only, no usable date: NACC721714_1312...958
            r"(NACC\d{6})",
            # 3. fallback non-NACC subjects: mri6846, mri202
            r"(mri\d+)",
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
        raw_demographics_path = os.path.join(source_dir, "..", "investigator_nacc69.csv")
        df = pd.read_csv(raw_demographics_path)

        df["participant_id"] = df["NACCID"]
        df["session_id"] = (
            df["VISITYR"].astype(str) + df["VISITMO"].astype(str).str.zfill(2) + df["VISITDAY"].astype(str).str.zfill(2)
        )
        df["age"] = df["NACCAGE"]
        df["sex"] = df["SEX"].map({1: "Male", 2: "Female"})

        df["group"] = None
        df.loc[df["NORMCOG"] == 1, "group"] = "Normal cognition and behavior"
        df.loc[df["DEMENTED"] == 1, "group"] = "Demented"  # set last → takes priority

        df = df[dataset_config.df_columns]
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
