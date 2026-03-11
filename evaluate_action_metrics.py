import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np


def read_lines(path):
    with open(path, "r") as handle:
        return [line.strip() for line in handle.readlines() if line.strip()]


def read_mapping(mapping_file):
    label_to_id = {}
    with open(mapping_file, "r") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            idx_str, label = line.split(maxsplit=1)
            label_to_id[label] = int(idx_str)
    if not label_to_id:
        raise ValueError(f"No labels found in mapping file: {mapping_file}")
    return label_to_id


def parse_label_file(path):
    """Supports:
    1) one label per line
    2) ASFormer 2-line format with header + space separated labels
    3) action_discrete.csv-like format: frame_id,label
    """
    lines = read_lines(path)
    if not lines:
        raise ValueError(f"Empty label file: {path}")

    if lines[0].startswith("### Frame level recognition"):
        payload = lines[1:]
        if not payload:
            raise ValueError(f"Invalid header-only prediction file: {path}")
        if len(payload) == 1 and " " in payload[0]:
            return payload[0].split()
        return payload

    if len(lines) == 1 and " " in lines[0] and "," not in lines[0]:
        return lines[0].split()

    if "," in lines[0]:
        labels = []
        for row in lines:
            parts = row.split(",")
            if len(parts) < 2:
                raise ValueError(f"Invalid csv-like row in {path}: {row}")
            labels.append(parts[1].strip())
        return labels

    return lines


def segment_labels(y):
    idxs = [0] + (np.nonzero(np.diff(y))[0] + 1).tolist() + [len(y)]
    return np.array([y[idxs[i]] for i in range(len(idxs) - 1)])


def segment_intervals(y):
    idxs = [0] + (np.nonzero(np.diff(y))[0] + 1).tolist() + [len(y)]
    return np.array([(idxs[i], idxs[i + 1]) for i in range(len(idxs) - 1)])


def frame_wise_accuracy(pred, gt):
    return float(np.mean(pred == gt))


def segmental_f1_at_k(pred, gt, n_classes, overlap=0.1, bg_class=None):
    true_intervals = segment_intervals(gt)
    true_labels = segment_labels(gt)
    pred_intervals = segment_intervals(pred)
    pred_labels = segment_labels(pred)

    if bg_class is not None:
        true_mask = true_labels != bg_class
        pred_mask = pred_labels != bg_class
        true_intervals = true_intervals[true_mask]
        true_labels = true_labels[true_mask]
        pred_intervals = pred_intervals[pred_mask]
        pred_labels = pred_labels[pred_mask]

    n_true = int(true_labels.shape[0])
    n_pred = int(pred_labels.shape[0])

    tp = np.zeros(n_classes, dtype=float)
    fp = np.zeros(n_classes, dtype=float)
    true_used = np.zeros(n_true, dtype=float)

    for j in range(n_pred):
        intersection = np.minimum(pred_intervals[j, 1], true_intervals[:, 1]) - np.maximum(
            pred_intervals[j, 0], true_intervals[:, 0]
        )
        union = np.maximum(pred_intervals[j, 1], true_intervals[:, 1]) - np.minimum(
            pred_intervals[j, 0], true_intervals[:, 0]
        )
        iou = (intersection / union) * (pred_labels[j] == true_labels)
        idx = int(iou.argmax())
        if iou[idx] >= overlap and not true_used[idx]:
            tp[int(pred_labels[j])] += 1
            true_used[idx] = 1
        else:
            fp[int(pred_labels[j])] += 1

    tp_sum = tp.sum()
    fp_sum = fp.sum()
    fn_sum = n_true - true_used.sum()

    precision = tp_sum / (tp_sum + fp_sum) if (tp_sum + fp_sum) > 0 else 0.0
    recall = tp_sum / (tp_sum + fn_sum) if (tp_sum + fn_sum) > 0 else 0.0
    if precision + recall == 0:
        return 0.0
    return float(2.0 * (precision * recall) / (precision + recall))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ground_truth_dir",
        default="./data/sar_rarp50/groundTruth",
        help="Directory containing ground truth .txt files",
    )
    parser.add_argument(
        "--prediction_dir",
        default="./results/sar_rarp50/challenge_ensemble_txt",
        help="Directory containing prediction .txt files",
    )
    parser.add_argument(
        "--file_list",
        default="./data/sar_rarp50/splits/challenge_test.bundle",
        help="Bundle file listing videos to evaluate",
    )
    parser.add_argument(
        "--mapping_file",
        default="./data/sar_rarp50/mapping.txt",
        help="Label mapping file",
    )
    parser.add_argument(
        "--f1_thresholds",
        default="10",
        help="Comma-separated thresholds k for F1@k",
    )
    parser.add_argument(
        "--strict_length",
        action="store_true",
        help="Require prediction and GT sequence lengths to match exactly",
    )
    args = parser.parse_args()

    gt_dir = Path(args.ground_truth_dir)
    pred_dir = Path(args.prediction_dir)
    label_to_id = read_mapping(args.mapping_file)
    n_classes = len(label_to_id)
    thresholds = [int(x.strip()) for x in args.f1_thresholds.split(",") if x.strip()]
    if not thresholds:
        raise ValueError("At least one F1 threshold is required")

    videos = read_lines(args.file_list)
    if not videos:
        raise ValueError(f"No videos found in bundle: {args.file_list}")

    per_video_rows = []
    acc_values = []
    f1_values = {k: [] for k in thresholds}

    for video in videos:
        video_name = Path(video).name
        stem = Path(video_name).stem
        gt_file = gt_dir / video_name
        pred_file = pred_dir / f"{stem}.txt"

        if not gt_file.is_file():
            raise FileNotFoundError(f"Missing GT file: {gt_file}")
        if not pred_file.is_file():
            raise FileNotFoundError(f"Missing prediction file: {pred_file}")

        gt_labels_raw = parse_label_file(gt_file)
        pred_labels_raw = parse_label_file(pred_file)

        if args.strict_length and len(gt_labels_raw) != len(pred_labels_raw):
            raise ValueError(
                f"Length mismatch for {video_name}: gt={len(gt_labels_raw)} pred={len(pred_labels_raw)}"
            )

        if len(gt_labels_raw) != len(pred_labels_raw):
            min_len = min(len(gt_labels_raw), len(pred_labels_raw))
            gt_labels_raw = gt_labels_raw[:min_len]
            pred_labels_raw = pred_labels_raw[:min_len]

        try:
            gt_ids = np.array([label_to_id[x] for x in gt_labels_raw], dtype=int)
            pred_ids = np.array([label_to_id[x] for x in pred_labels_raw], dtype=int)
        except KeyError as err:
            raise KeyError(f"Unknown label {err} in {video_name}. Check mapping file.")

        acc = frame_wise_accuracy(pred_ids, gt_ids)
        row = {
            "video_id": stem,
            "num_frames": int(len(gt_ids)),
            "ar_acc": acc,
        }
        acc_values.append(acc)

        for k in thresholds:
            f1 = segmental_f1_at_k(pred_ids, gt_ids, n_classes=n_classes, overlap=k / 100.0)
            row[f"ar_f1@{k}"] = f1
            f1_values[k].append(f1)

        per_video_rows.append(row)

    fwa_avg = float(np.mean(acc_values))
    summary = {
        "num_videos": len(per_video_rows),
        "ar_acc": fwa_avg,
    }
    for k in thresholds:
        summary[f"ar_f1@{k}"] = float(np.mean(f1_values[k]))

    if 10 in thresholds:
        summary["action_score"] = float(
            np.sqrt(summary["ar_acc"] * summary["ar_f1@10"])
        )
    else:
        summary["action_score"] = None

    per_video_csv = pred_dir / "per_video_results.csv"
    final_csv = pred_dir / "final_results.csv"

    os.makedirs(pred_dir, exist_ok=True)
    per_video_fields = ["video_id", "num_frames", "ar_acc"] + [f"ar_f1@{k}" for k in thresholds]
    with open(per_video_csv, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=per_video_fields)
        writer.writeheader()
        writer.writerows(per_video_rows)

    final_row = dict(summary)
    final_row.pop("num_videos", None)
    final_fields = ["ar_acc"] + [f"ar_f1@{k}" for k in thresholds] + ["action_score"]
    with open(final_csv, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=final_fields)
        writer.writeheader()
        writer.writerow({k: final_row.get(k) for k in final_fields})

    print("=== Action Recognition Metrics ===")
    print(f"Videos: {summary['num_videos']}")
    print(f"Frame-wise accuracy (avg): {summary['ar_acc']:.6f}")
    for k in thresholds:
        print(f"Segmental F1@{k} (avg): {summary[f'ar_f1@{k}']:.6f}")
    if summary["action_score"] is not None:
        print(
            "Action recognition final score (sqrt(FWAavg * F1@10avg)): "
            f"{summary['action_score']:.6f}"
        )
    else:
        print("Action recognition final score: not computed (F1@10 not requested)")
    print(f"Per-video metrics saved to: {per_video_csv}")
    print(f"Final score saved to: {final_csv}")


if __name__ == "__main__":
    main()