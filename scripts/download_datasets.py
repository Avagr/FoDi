#!/usr/bin/env python3
"""CLI tool to download datasets training/eval data"""
import argparse
import logging
import sys
from typing import List

from fodi.data.get_dataset import get_all_dataset_classes, get_dataset_class_by_name
from fodi.util import prepare_cli_environment


def download_datasets(datasets: List, n_procs: int = 8):
    failed_datasets = []
    for i, dataset in enumerate(datasets, 1):
        name = dataset.__name__
        logging.info(f"[{i}/{len(datasets)}] Downloading dataset: {name}")
        try:
            dataset.download(n_procs=n_procs)
            logging.info(f"✓ Successfully downloaded: {name}")
        except KeyboardInterrupt as e:
            raise e
        except Exception as e:
            logging.error(f"✗ Failed to download {name}: {e}\n{e.__traceback__}")
            failed_datasets.append((name, str(e)))
            raise e

    # Summary
    logging.info("\n" + "="*60)
    logging.info(f"Download complete: {len(datasets) - len(failed_datasets)}/{len(datasets)} succeeded")

    if failed_datasets:
        logging.error("\nFailed datasets:")
        for name, error in failed_datasets:
            logging.error(f"  - {name}: {error}")
        return 1
    return 0


TRAIN_DATASETS = [
    "pixmo_cap",
    "pixmo_cap_qa",
    "pixmo_ask_model_anything",
    "tulu4",
    "a_okvqa_da",
    "okvqa",
    "ai2_diagram_v2_mix_transparent",
    "text_vqa",
    "cosyn_document",
    "mantis_instruct_llava_665k_multi_multi_only_max2",
    "cosyn_chart_exp",
    "chart_qa_weighted",
    "doc_qa",
]
"""The datasets of the `v5` training mixture of launch_scripts/sft.py"""

EVAL_DATASETS = [
    "charxiv_reasoning",
    "charxiv_descriptive",
    "capability",
    "ai2_diagram_v2_mix_transparent",
    "real_world_qa_no_instruction",
    "mmmu_test",
    "blink",
    "cv_bench",
    "caption_qa",
]
"""The datasets of `MAIN_EVAL_TASKS` in launch_scripts/eval_molmo2.py"""

DATASET_GROUPS = {
    "train": TRAIN_DATASETS,
    "eval": EVAL_DATASETS,
    "all": TRAIN_DATASETS + EVAL_DATASETS,
}


def main():
    prepare_cli_environment()

    parser = argparse.ArgumentParser(
        description="Download datasets for Molmo training/evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Available datasets:
  train                  - The datasets of the training mixture
  eval                   - The datasets of the evaluation tasks
  all                    - Both
  Individual datasets:   - See TRAIN_DATASETS and EVAL_DATASETS in script

Examples:
  # Download a single dataset
  python {sys.argv[0]} text_vqa

  # Download multiple datasets
  python {sys.argv[0]} text_vqa doc_qa chart_qa_weighted

  # Download all datasets
  python {sys.argv[0]} all

  # Download dataset group
  python {sys.argv[0]} eval

  # Download with more parallel processes
  python {sys.argv[0]} text_vqa --n-procs 16
"""
    )

    parser.add_argument(
        "datasets",
        nargs="+",
        help="Dataset name(s) to download, or 'train', 'eval' or 'all'"
    )

    parser.add_argument(
        "--n-procs",
        type=int,
        default=8,
        help="Number of parallel processes to use for downloading (default: 8)"
    )

    args = parser.parse_args()
    datasets_to_download = {}  # dictionary to preserve insertion order
    dataset_classes = get_all_dataset_classes()
    for name in args.datasets:
        if name in DATASET_GROUPS:
            for dataset_name in DATASET_GROUPS[name]:
                datasets_to_download[get_dataset_class_by_name(dataset_name)] = None
        else:
            matches = [cls for cls in dataset_classes if cls.__name__.lower() == name.lower()]
            if len(matches) == 1:
                datasets_to_download[matches[0]] = None
            else:
                try:
                    datasets_to_download[get_dataset_class_by_name(name)] = None
                except NotImplementedError:
                    raise ValueError(f"No dataset or dataset class found with name {name}.")

    return download_datasets(list(datasets_to_download.keys()), n_procs=args.n_procs)


if __name__ == "__main__":
    sys.exit(main())
