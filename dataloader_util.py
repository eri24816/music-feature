from pathlib import Path

from dataset import SegmentDataset
from music_data_analysis import Pianoroll, SongSegment
from token_sequence import TokenSequence

frames_per_bar = 32

def transform(segment: SongSegment):
    pr = segment.read_pianoroll('pianoroll')
    pre = TokenSequence.tokenize(pr.slice(0,64))
    post = TokenSequence.tokenize(pr.slice(64,128))

    assert pre.full_duration == post.full_duration == 64, f"{pre} {post}"

    return pre, post

def create_dataset(length: int):
    return SegmentDataset(Path('W:/piano-ai/pop80k_k'), transform=transform, length=length)

def collate_fn(batch: list[tuple[TokenSequence, TokenSequence]]):
    result = []
    for item in zip(*batch):
        result.append(TokenSequence.cat_batch_dim(item))
    return result

import logging
from typing import Callable
from torch.utils.data import DataLoader, Dataset

class DatasetWrapper(Dataset):
    def __init__(self, create_dataset_fn: Callable, length: int):
        self.create_dataset_fn = create_dataset_fn
        self.initialized = False
        self.length = length

    def initialize(self):
        logging.info("Initializing DatasetWrapper")
        self.initialized = True
        self.dataset = self.create_dataset_fn(32*4)

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        if not self.initialized:
            self.initialize()
        return self.dataset[idx]
        

class DataloaderNoCopy(DataLoader):
    '''
    DataLoader that does not copy the dataset. It creates a dataset in each worker.
    '''
    def __init__(self, create_dataset_fn: Callable, *args, **kwargs):
        length = create_dataset_fn(32*4).__len__()
        super().__init__(DatasetWrapper(create_dataset_fn, length=length), *args, **kwargs)

