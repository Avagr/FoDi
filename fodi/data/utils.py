import logging
import os
import shutil
import uuid
import zipfile
from os.path import join, exists
from pathlib import Path

import datasets
import numpy as np
import requests
from tqdm import tqdm

from fodi.io import dir_is_empty

log = logging.getLogger(__name__)


def save_local_dataset(dataset: datasets.Dataset, location: str, n_procs, n_val=None):
    if len(dataset) == 0:
        raise ValueError("Given an empty dataset")
    if n_val:
        split = dataset.train_test_split(test_size=n_val, seed=96817)
        dataset = datasets.DatasetDict(train=split["train"], validation=split["test"])
    logging.info(f"Preparing local HF dataset at {location}...")
    if exists(location):
        logging.info(f"{location} already exists, it will be removed")
        shutil.rmtree(location)
    dataset.save_to_disk(location)
    logging.info("Done")


def maybe_download_and_unzip(location, url, expected_dir=None):
    expected_dir = join(location, expected_dir) if expected_dir else location
    expected_dir = Path(expected_dir)
    if exists(expected_dir) and not dir_is_empty(expected_dir):
        log.info(f"Skip downloading {url} since {expected_dir} exists")
    else:
        download_and_unzip(location, url)


def download_and_unzip(location, url):
    unique_id = str(uuid.uuid4())

    os.makedirs(location, exist_ok=True)
    download_path = join(location, unique_id)

    try:
        # Download the file
        log.info(f"Downloading from {url} to {download_path}...")
        _download_file(url, download_path)

        # Extract the zip file
        log.info(f"Extracting to {location}...")
        with zipfile.ZipFile(download_path, 'r') as zip_ref:
            zip_ref.extractall(location)
        log.info("Extraction complete!")

    finally:
        # Always clean up the zip file, even if extraction fails
        if os.path.exists(download_path):
            os.remove(download_path)
            log.info(f"Removed {download_path}")


def _download_file(url, filename):
    # Send a GET request to the URL
    response = requests.get(url, stream=True)
    # Get the total file size
    total_size = int(response.headers.get('content-length', 0))

    # Open the local file to write the downloaded content
    with open(filename, 'wb') as file, tqdm(
        desc=filename,
        total=total_size,
        unit='iB',
        unit_scale=True,
        unit_divisor=1024,
    ) as progress_bar:
        for data in response.iter_content(chunk_size=1024):
            size = file.write(data)
            progress_bar.update(size)


def make_random_state(seed: int, *seeds: int) -> np.random.RandomState:
    ss = np.random.SeedSequence(seed, spawn_key=seeds)
    return np.random.RandomState(np.random.MT19937(ss))