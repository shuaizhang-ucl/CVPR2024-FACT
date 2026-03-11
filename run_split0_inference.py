#!/usr/bin/env python3

import argparse
import os
from pathlib import Path

import torch
from yacs.config import CfgNode

try:
    from .configs.default import get_cfg_defaults
    from .utils.dataset import DataLoader, create_dataset
    from .utils.evaluate import Checkpoint
    from .utils.utils import expand_frame_label
except (ImportError, ValueError):
    from configs.default import get_cfg_defaults
    from utils.dataset import DataLoader, create_dataset
    from utils.evaluate import Checkpoint
    from utils.utils import expand_frame_label


def build_model(cfg: CfgNode, dataset):
    if cfg.dataset == "epic":
        try:
            from .models.blocks_SepVerbNoun import FACT
        except (ImportError, ValueError):
            from models.blocks_SepVerbNoun import FACT
        model = FACT(cfg, dataset.input_dimension, 98, 301)
    else:
        try:
            from .models.blocks import FACT
        except (ImportError, ValueError):
            from models.blocks import FACT
        model = FACT(cfg, dataset.input_dimension, dataset.nclasses)
    return model


def find_best_weight(split_dir: Path) -> Path:
    best_ckpt = split_dir / "best_ckpt.gz"
    if best_ckpt.is_file():
        ckpt = Checkpoint.load(str(best_ckpt))
        iter_id = int(ckpt.iteration)
        candidate = split_dir / "ckpts" / f"network.iter-{iter_id}.net"
        if candidate.is_file():
            return candidate

    ckpt_dir = split_dir / "ckpts"
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint dir not found: {ckpt_dir}")

    iters = []
    for f in ckpt_dir.glob("network.iter-*.net"):
        name = f.name
        try:
            iters.append((int(name.split("-")[-1].split(".")[0]), f))
        except ValueError:
            pass

    if not iters:
        raise FileNotFoundError(f"No network.iter-*.net found in {ckpt_dir}")

    iters.sort(key=lambda x: x[0])
    return iters[-1][1]


def write_prediction(pred_file: Path, labels):
    with open(pred_file, "w") as handle:
        handle.write("### Frame level recognition: ###\n")
        handle.write(" ".join(labels))


def infer_one_split(cfg_file: str, log_root: Path, split_name: str, eval_split_name: str, output_subdir: str):
    cfg = get_cfg_defaults()
    cfg.merge_from_file(cfg_file)
    cfg.defrost()

    # Evaluate all models on the same held-out test split (e.g., split0).
    cfg.split = eval_split_name
    cfg.aux.debug = True
    cfg.freeze()

    _, test_dataset = create_dataset(cfg)
    loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    split_dir = log_root / split_name
    weight_path = find_best_weight(split_dir)

    model = build_model(cfg, test_dataset)
    state = torch.load(weight_path, map_location="cpu")
    if "frame_pe.pe" in state:
        del state["frame_pe.pe"]
    if "action_pe.pe" in state:
        del state["action_pe.pe"]
    model.load_state_dict(state, strict=False)
    model.cuda().eval()

    out_dir = split_dir / output_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for vnames, seq_list, train_label_list, eval_label_list in loader:
            seq_list = [x.cuda() for x in seq_list]
            train_label_list = [x.cuda() for x in train_label_list]

            video_saves = model(seq_list, train_label_list)

            vname = vnames[0]
            pred_ids = video_saves[0]["pred"]
            pred_ids = expand_frame_label(pred_ids, len(eval_label_list[0]))
            pred_labels = [test_dataset.index2label[int(i)] for i in pred_ids]

            stem = Path(vname).stem
            write_prediction(out_dir / stem, pred_labels)

    print(f"[{split_name}] weights: {weight_path}")
    print(f"[{split_name}] predictions saved to: {out_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cfg",
        default="configs/sar_rarp50_reproduce_summer.yaml",
        help="Config yaml used to build model/dataset",
    )
    parser.add_argument(
        "--log_root",
        default="./log/sar_rarp50_reproduce_summer",
        help="Directory containing split1..split5 with best_ckpt.gz and ckpts/",
    )
    parser.add_argument(
        "--splits",
        default="split1,split2,split3,split4,split5",
        help="Comma-separated model splits to evaluate",
    )
    parser.add_argument(
        "--eval_split",
        default="split0",
        help="Which test split bundle to evaluate on (e.g., split0 => test.split0.bundle)",
    )
    parser.add_argument(
        "--output_subdir",
        default="test_split0_preds",
        help="Per-split output directory name under each split folder",
    )
    args = parser.parse_args()

    log_root = Path(args.log_root)
    splits = [x.strip() for x in args.splits.split(",") if x.strip()]
    if not splits:
        raise ValueError("No splits provided")

    for split_name in splits:
        infer_one_split(
            cfg_file=args.cfg,
            log_root=log_root,
            split_name=split_name,
            eval_split_name=args.eval_split,
            output_subdir=args.output_subdir,
        )


if __name__ == "__main__":
    main()
