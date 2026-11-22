"""
Download general English text (FineWeb-Edu + Wikipedia) and write ONE text file,
documents separated by <|endoftext|> lines - the same format as TinyStories,
so prepare.py works on it unchanged.

    python get_general_data.py /tmp/data/general.txt --chars 4400000000 --wiki_share 0.15

FineWeb-Edu: educational web pages, filtered for quality (what Karpathy uses for GPT-2).
Wikipedia:   encyclopedia articles (facts, explanations).
The two are interleaved (mixed together) so every part of the file - including the
10% used for validation - has the same ~85/15 mix.

You can also pass local .parquet files (for testing) with --fineweb_files / --wiki_files.
"""

import argparse
import os
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

EOT = "<|endoftext|>"
FINEWEB_URL = "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/{:03d}_00000.parquet"
WIKI_URL = "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.en/train-{:05d}-of-00041.parquet"


def download(url, dest):
    if not os.path.exists(dest):
        print(f"downloading {url.split('/')[-1]} ...", flush=True)
        urllib.request.urlretrieve(url, dest)
    return dest


# ===== [Notes 6] My data: FineWeb-Edu + Wikipedia =====
def documents(paths):
    """Yield the text of every document, file after file, without loading a whole file into RAM."""
    for path in paths:
        f = pq.ParquetFile(path)
        for batch in f.iter_batches(batch_size=2000, columns=["text"]):
            for text in batch.column("text").to_pylist():
                text = (text or "").strip()
                if text and EOT not in text:
                    yield text


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--chars", type=float, default=4.4e9, help="total characters to write (~4.4 chars per token)")
    p.add_argument("--wiki_share", type=float, default=0.15)
    p.add_argument("--n_fineweb", type=int, default=2, help="FineWeb-Edu files to download (~2.15 GB each)")
    p.add_argument("--n_wiki", type=int, default=2, help="Wikipedia files to download (~400 MB each)")
    p.add_argument("--fineweb_files", nargs="*", help="use these local files instead of downloading")
    p.add_argument("--wiki_files", nargs="*", help="use these local files instead of downloading")
    p.add_argument("--tmp", default="/tmp/raw")
    args = p.parse_args()

    Path(args.tmp).mkdir(parents=True, exist_ok=True)
    fw_files = args.fineweb_files or [download(FINEWEB_URL.format(i), f"{args.tmp}/fineweb_{i}.parquet")
                                      for i in range(args.n_fineweb)]
    wk_files = args.wiki_files or [download(WIKI_URL.format(i), f"{args.tmp}/wiki_{i}.parquet")
                                   for i in range(args.n_wiki)]

    fw, wk = documents(fw_files), documents(wk_files)
    fw_chars = wk_chars = docs = 0
    fw_done = wk_done = False
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as out:
        while fw_chars + wk_chars < args.chars and not (fw_done and wk_done):
            total = fw_chars + wk_chars
            # [Notes 6] Pick whichever source is behind its share, so the mix stays ~85/15 all the way through.
            want_wiki = (wk_chars < args.wiki_share * total or fw_done) and not wk_done
            try:
                text = next(wk if want_wiki else fw)
            except StopIteration:
                if want_wiki:
                    wk_done = True
                else:
                    fw_done = True
                continue
            out.write(text + "\n" + EOT + "\n")
            docs += 1
            if want_wiki:
                wk_chars += len(text)
            else:
                fw_chars += len(text)
            if docs % 200_000 == 0:
                print(f"{docs:,} documents, {(fw_chars + wk_chars) / 1e9:.2f}B chars", flush=True)

    total = fw_chars + wk_chars
    print(f"done: {docs:,} documents, {total / 1e9:.2f}B chars "
          f"(FineWeb-Edu {fw_chars / total:.0%}, Wikipedia {wk_chars / total:.0%})")
    if not (args.fineweb_files or args.wiki_files):
        for f in fw_files + wk_files:  # free the disk space
            os.remove(f)


if __name__ == "__main__":
    main()
