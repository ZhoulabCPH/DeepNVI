import random
from collections import Counter

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader


def _map_label(raw_label, n_class):
    if n_class == 3:
        return {0: 0, 1: 1, 2: 2}.get(raw_label, raw_label)
    if n_class == 2:
        return {0: 0, 1: 1}.get(raw_label, raw_label)
    return raw_label


def _read_h5_split(h5_path, n_class):
    data_split = {}
    data_names = []
    if not h5_path:
        return data_split, data_names

    with h5py.File(h5_path, "r") as h5_data:
        data_names = list(h5_data.keys())
        for slide_id in data_names:
            slide = h5_data[slide_id]
            label = _map_label(slide.attrs["label"], n_class)
            feat = slide["feats"][:]
            coords = slide["coords"][:]
            data_split[slide_id] = {"input": feat, "coords": coords, "label": label}

    return data_split, data_names


def split_dataset_CRC_1(file_path, testfile_path, testfile_path2, seed, train_ratio, val_ratio, test_ratio, n_class):
    """
    Read HDF5 features and perform one-shot random split into train/val/internal_test.
    """
    np.random.seed(seed)

    with h5py.File(file_path, "r") as h5_data:
        slide_names = list(h5_data.keys())
        np.random.shuffle(slide_names)

        total = len(slide_names)
        if test_ratio == 0:
            total_ratio = train_ratio + val_ratio
            train_end = int(total * (train_ratio / total_ratio))
            train_names = slide_names[:train_end]
            val_names = slide_names[train_end:]
            internal_test_names = []
        else:
            total_ratio = train_ratio + val_ratio + test_ratio
            train_end = int(total * (train_ratio / total_ratio))
            val_end = train_end + int(total * (val_ratio / total_ratio))
            train_names = slide_names[:train_end]
            val_names = slide_names[train_end:val_end]
            internal_test_names = slide_names[val_end:]

        train_split, val_split, internal_test_split = {}, {}, {}

        for slide_id in train_names:
            slide = h5_data[slide_id]
            label = _map_label(slide.attrs["label"], n_class)
            train_split[slide_id] = {
                "input": slide["feats"][:],
                "coords": slide["coords"][:],
                "label": label,
            }

        for slide_id in val_names:
            slide = h5_data[slide_id]
            label = _map_label(slide.attrs["label"], n_class)
            val_split[slide_id] = {
                "input": slide["feats"][:],
                "coords": slide["coords"][:],
                "label": label,
            }

        if test_ratio > 0:
            for slide_id in internal_test_names:
                slide = h5_data[slide_id]
                label = _map_label(slide.attrs["label"], n_class)
                internal_test_split[slide_id] = {
                    "input": slide["feats"][:],
                    "coords": slide["coords"][:],
                    "label": label,
                }

    external_test_split, external_test_names = _read_h5_split(testfile_path, n_class)
    external_test_split2, external_test_names2 = _read_h5_split(testfile_path2, n_class)

    def get_class_distribution(split):
        labels = [data["label"] for data in split.values()]
        return dict(Counter(labels))

    print("\nDataset statistics:")
    print(f"Train size: {len(train_names)}")
    print(f"Val size: {len(val_names)}")
    if test_ratio > 0:
        print(f"Internal test size: {len(internal_test_names)}")
    print(f"External test 1 size: {len(external_test_names)}")
    print(f"External test 2 size: {len(external_test_names2)}")

    print("\nClass distribution:")
    print("Train:", get_class_distribution(train_split))
    print("Val:", get_class_distribution(val_split))
    if test_ratio > 0:
        print("Internal test:", get_class_distribution(internal_test_split))
    print("External test 1:", get_class_distribution(external_test_split))
    if external_test_split2:
        print("External test 2:", get_class_distribution(external_test_split2))

    return (
        train_split,
        train_names,
        val_split,
        val_names,
        internal_test_split,
        internal_test_names,
        external_test_split,
        external_test_names,
        external_test_split2,
        external_test_names2,
    )


class HDF5_feat_dataset2(object):
    def __init__(self, data_dict, data_names):
        self.data_dict = data_dict
        self.data_names = data_names

        self.bag_sizes = [self.data_dict[name]["input"].shape[0] for name in self.data_names]
        if self.data_names:
            print("Dataset statistics:")
            print(f"Total number of bags: {len(self.data_names)}")
            print(f"Average instances per bag: {sum(self.bag_sizes) / len(self.bag_sizes):.1f}")
            print(f"Max instances in a bag: {max(self.bag_sizes)}")
            print(f"Min instances in a bag: {min(self.bag_sizes)}")
        else:
            print("Dataset is empty")

    def __len__(self):
        return len(self.data_names)

    def __getitem__(self, index):
        slide_id = self.data_names[index]
        bag_data = self.data_dict[slide_id]

        input_data = torch.tensor(bag_data["input"], dtype=torch.float32)
        if len(input_data.shape) == 1:
            input_data = input_data.unsqueeze(0)

        label = torch.tensor(bag_data["label"], dtype=torch.long)
        result = {
            "input": input_data,
            "label": label,
            "slide_id": slide_id,
        }

        if "coords" in bag_data:
            result["coords"] = torch.tensor(bag_data["coords"])

        return result


def generate_fewshot_dataset(train_split, train_names, num_shots):
    if num_shots < len(train_names) and num_shots > 0:
        labels = [it["label"] for it in train_split.values()]
        train_split_ = {}
        train_names_ = []
        for l in set(labels):
            indices = [index for index, element in enumerate(labels) if element == l]
            selected_indices = random.sample(indices, num_shots)
            names = [train_names[index] for index in selected_indices]
            train_names_ += names
            split = {name: train_split[name] for name in names}
            train_split_.update(split)
        return train_split_, train_names_
    return train_split, train_names


def build_HDF5_feat_dataset(file_path, testfile_path, testfile_path2, seed, train_ratio, val_ratio, test_ratio, conf):
    train_split, train_names, val_split, val_names, internal_test_split, internal_test_names, external_test_split, external_test_names, external_test_split2, external_test_names2 = split_dataset_CRC_1(
        file_path, testfile_path, testfile_path2, seed, train_ratio, val_ratio, test_ratio, conf.n_class
    )

    train_split, train_names = generate_fewshot_dataset(train_split, train_names, num_shots=conf.n_shot)

    return (
        HDF5_feat_dataset2(train_split, train_names),
        HDF5_feat_dataset2(val_split, val_names),
        HDF5_feat_dataset2(internal_test_split, internal_test_names),
        HDF5_feat_dataset2(external_test_split, external_test_names),
        HDF5_feat_dataset2(external_test_split2, external_test_names2),
    )


def collate_MIL(batch):
    """
    Custom collate function for MIL batches.
    """
    max_instances = max(item["input"].shape[0] for item in batch)
    feat_dim = batch[0]["input"].shape[1]
    batch_size = len(batch)

    padded_inputs = torch.zeros((batch_size, max_instances, feat_dim))
    labels = torch.zeros(batch_size, dtype=torch.long)
    slide_ids = []

    for idx, item in enumerate(batch):
        n_instances = item["input"].shape[0]
        padded_inputs[idx, :n_instances, :] = item["input"]
        labels[idx] = item["label"]
        slide_ids.append(item["slide_id"])

    result = {"input": padded_inputs, "label": labels, "slide_id": slide_ids}

    if "coords" in batch[0]:
        coords = [item["coords"] for item in batch]
        max_coords = max(c.shape[0] for c in coords)
        padded_coords = torch.zeros((batch_size, max_coords, coords[0].shape[1]))
        for idx, item in enumerate(batch):
            n_coords = item["coords"].shape[0]
            padded_coords[idx, :n_coords, :] = item["coords"]
        result["coords"] = padded_coords

    return result


def create_data_loaders(train_data, val_data, internal_test_data, external_test_split, external_test_split2, conf):
    if train_data is not None and len(train_data) > 0:
        train_loader = DataLoader(
            train_data,
            batch_size=conf.B,
            shuffle=True,
            num_workers=conf.n_worker,
            pin_memory=conf.pin_memory,
            collate_fn=collate_MIL,
        )
    else:
        train_loader = None
        print("Skip creating train loader (evaluate mode or empty dataset).")

    if val_data is not None and len(val_data) > 0:
        val_loader = DataLoader(
            val_data,
            batch_size=conf.B,
            shuffle=False,
            num_workers=conf.n_worker,
            pin_memory=conf.pin_memory,
            collate_fn=collate_MIL,
        )
    else:
        val_loader = None
        print("Warning: val dataset is empty")

    if internal_test_data is not None and len(internal_test_data) > 0:
        internal_test_loader = DataLoader(
            internal_test_data,
            batch_size=conf.B,
            shuffle=False,
            num_workers=conf.n_worker,
            pin_memory=conf.pin_memory,
            collate_fn=collate_MIL,
        )
    else:
        internal_test_loader = None

    if external_test_split is not None and len(external_test_split) > 0:
        external_test_loader = DataLoader(
            external_test_split,
            batch_size=conf.B,
            shuffle=False,
            num_workers=conf.n_worker,
            pin_memory=conf.pin_memory,
            collate_fn=collate_MIL,
        )
    else:
        external_test_loader = None

    external_test_loader2 = None
    if external_test_split2 is not None and len(external_test_split2) > 0:
        external_test_loader2 = DataLoader(
            external_test_split2,
            batch_size=conf.B,
            shuffle=False,
            num_workers=conf.n_worker,
            pin_memory=conf.pin_memory,
            collate_fn=collate_MIL,
        )

    return train_loader, val_loader, internal_test_loader, external_test_loader, external_test_loader2
