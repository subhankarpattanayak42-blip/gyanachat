#!/usr/bin/env python3
"""Download real text corpora for training."""

import os
import sys
import urllib.request
import urllib.error

CORPORA = {
    'tiny_shakespeare': {
        'url': 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt',
        'desc': 'Shakespeare plays (~1MB, 100K chars)'
    },
    'pride_prejudice': {
        'url': 'https://www.gutenberg.org/files/1342/1342-0.txt',
        'desc': 'Pride and Prejudice (~700KB)'
    },
    'sherlock_holmes': {
        'url': 'https://www.gutenberg.org/files/1661/1661-0.txt',
        'desc': 'Sherlock Holmes (~600KB)'
    },
    'alice_wonderland': {
        'url': 'https://www.gutenberg.org/files/11/11-0.txt',
        'desc': 'Alice in Wonderland (~170KB)'
    },
}


def download(url, dest, retries=3):
    """Download a URL to a file with retries."""
    for attempt in range(retries):
        try:
            print(f"  downloading {os.path.basename(dest)}... ", end='', flush=True)
            urllib.request.urlretrieve(url, dest)
            size = os.path.getsize(dest)
            print(f"OK ({size:,} bytes)")
            return True
        except urllib.error.HTTPError as e:
            print(f"HTTP {e.code}")
            if attempt < retries - 1:
                continue
            return False
        except Exception as e:
            print(f"ERROR: {e}")
            if attempt < retries - 1:
                continue
            return False
    return False


def fetch_corpora(names=None, out_dir='data/raw'):
    """Download specified corpora. If names is None, download all."""
    os.makedirs(out_dir, exist_ok=True)
    names = names or list(CORPORA.keys())

    downloaded = []
    for name in names:
        info = CORPORA.get(name)
        if not info:
            print(f"Unknown corpus: {name}")
            continue
        dest = os.path.join(out_dir, f'{name}.txt')
        if os.path.exists(dest):
            print(f"  {name}: already exists ({os.path.getsize(dest):,} bytes)")
            downloaded.append(dest)
            continue
        if download(info['url'], dest):
            downloaded.append(dest)
        else:
            print(f"  FAILED: {info['desc']}")

    return downloaded


def combine_files(file_paths, output_path, separator='\n\n' + '='*80 + '\n\n'):
    """Concatenate multiple files into one with separators."""
    with open(output_path, 'w', encoding='utf-8') as out:
        for path in file_paths:
            with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                out.write(f.read())
            out.write(separator)
    size = os.path.getsize(output_path)
    print(f"Combined -> {output_path} ({size:,} bytes)")
    return output_path


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Download text corpora for GyanaChat training')
    parser.add_argument('--names', nargs='+', default=None, help=f'Names to download: {list(CORPORA.keys())}')
    parser.add_argument('--out_dir', type=str, default='data/raw')
    parser.add_argument('--combine', type=str, default=None, help='Path to combined output')
    args = parser.parse_args()

    files = fetch_corpora(args.names, args.out_dir)

    if args.combine and files:
        combine_files(files, args.combine)

    print(f"\nDownloaded {len(files)} file(s).")
    return files


if __name__ == '__main__':
    main()
