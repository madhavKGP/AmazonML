import re
import os
import pandas as pd
import multiprocessing
from time import time as timer
from tqdm import tqdm
import numpy as np
from pathlib import Path
from functools import partial
import requests
import urllib

def download_image(image_link, savefolder):
    if(isinstance(image_link, str)):
        filename = Path(image_link).name
        image_save_path = os.path.join(savefolder, filename)
        if(not os.path.exists(image_save_path)):
            try:
                urllib.request.urlretrieve(image_link, image_save_path)    
            except Exception as ex:
                print('Warning: Not able to download - {}\n{}'.format(image_link, ex))
        else:
            return
    return

def download_images(image_links, download_folder):
    if not os.path.exists(download_folder):
        os.makedirs(download_folder)
    results = []
    download_image_partial = partial(download_image, savefolder=download_folder)
    with multiprocessing.Pool(100) as pool:
        for result in tqdm(pool.imap(download_image_partial, image_links), total=len(image_links)):
            results.append(result)
        pool.close()
        pool.join()

def download_images_batch(image_links, download_folder, batch_size=2000):
    """
    Download images in batches to avoid memory issues with large datasets.
    
    Args:
        image_links: List of image URLs to download
        download_folder: Directory to save images
        batch_size: Number of images to process in each batch (default: 2000)
    """
    if not os.path.exists(download_folder):
        os.makedirs(download_folder)
    
    total_images = len(image_links)
    num_batches = (total_images + batch_size - 1) // batch_size  # Ceiling division
    
    print(f"Processing {total_images} images in {num_batches} batches of {batch_size}")
    
    for batch_idx in range(num_batches):
        start_idx = batch_idx * batch_size
        end_idx = min((batch_idx + 1) * batch_size, total_images)
        batch_links = image_links[start_idx:end_idx]
        
        print(f"Processing batch {batch_idx + 1}/{num_batches} (images {start_idx + 1}-{end_idx})")
        
        # Process current batch
        results = []
        download_image_partial = partial(download_image, savefolder=download_folder)
        with multiprocessing.Pool(100) as pool:
            for result in tqdm(pool.imap(download_image_partial, batch_links), 
                             total=len(batch_links), 
                             desc=f"Batch {batch_idx + 1}"):
                results.append(result)
            pool.close()
            pool.join()
        
        print(f"Completed batch {batch_idx + 1}/{num_batches}")
    
    print("All batches completed!")