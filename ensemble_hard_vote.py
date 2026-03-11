import argparse
import os
from collections import Counter


def read_lines(path):
    with open(path, "r") as handle:
        return handle.read().splitlines()


def read_prediction_tokens(pred_file):
    lines = read_lines(pred_file)
    if len(lines) < 2:
        raise ValueError(f"Invalid prediction file format: {pred_file}")
    return lines[1].split()


def write_prediction_tokens(output_file, tokens):
    with open(output_file, "w") as handle:
        handle.write("### Frame level recognition: ###\n")
        handle.write(" ".join(tokens))


def write_prediction_tokens_txt(output_file, tokens, include_header=False):
    with open(output_file, "w") as handle:
        if include_header:
            handle.write("### Frame level recognition: ###\n")
        # One label per line so row count equals frame count.
        handle.write("\n".join(tokens))


def hard_vote_framewise(token_lists):
    length_set = {len(tokens) for tokens in token_lists}
    if len(length_set) != 1:
        raise ValueError(f"Prediction lengths mismatch: {sorted(length_set)}")

    num_frames = len(token_lists[0])
    voted = []
    for frame_idx in range(num_frames):
        labels = [tokens[frame_idx] for tokens in token_lists]
        counter = Counter(labels)
        best_count = max(counter.values())
        winners = {label for label, count in counter.items() if count == best_count}
        for label in labels:
            if label in winners:
                voted.append(label)
                break
    return voted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file_list", required=True, help="Path to bundle file listing videos to ensemble")
    parser.add_argument("--prediction_dirs", nargs="+", required=True,
                        help="Prediction directories from different models, each containing per-video files")
    parser.add_argument("--output_dir", required=True, help="Output directory for ensembled predictions")
    parser.add_argument("--output_txt", action="store_true",
                        help="Write output files as .txt with one predicted label per line")
    parser.add_argument("--include_header", action="store_true",
                        help="When used with --output_txt, include the default header on first line")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    videos = [line for line in read_lines(args.file_list) if line.strip()]
    if not videos:
        raise ValueError(f"No videos found in file list: {args.file_list}")

    for directory in args.prediction_dirs:
        if not os.path.isdir(directory):
            raise ValueError(f"Prediction directory not found: {directory}")

    for video in videos:
        stem = os.path.splitext(os.path.basename(video))[0]
        token_lists = []
        for pred_dir in args.prediction_dirs:
            pred_file = os.path.join(pred_dir, stem)
            if not os.path.isfile(pred_file):
                raise FileNotFoundError(f"Missing prediction file: {pred_file}")
            token_lists.append(read_prediction_tokens(pred_file))

        voted_tokens = hard_vote_framewise(token_lists)
        if args.output_txt:
            output_file = os.path.join(args.output_dir, stem + ".txt")
            write_prediction_tokens_txt(output_file, voted_tokens, include_header=args.include_header)
        else:
            output_file = os.path.join(args.output_dir, stem)
            write_prediction_tokens(output_file, voted_tokens)

    print(f"Done. Ensembled {len(videos)} videos into: {args.output_dir}")


if __name__ == "__main__":
    main()
