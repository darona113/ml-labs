"""Запуск notebook-файлов с сохранением выводов и остановкой при ошибке."""

import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parent


def run(name):
    path = ROOT / 'notebooks' / name
    print(f'Executing {path.name}', flush=True)
    book = nbformat.read(path, as_version=4)
    NotebookClient(book, timeout=1800, kernel_name='python3', record_timing=False,
                   resources={'metadata': {'path': str(path.parent)}}).execute()
    path.write_text(nbformat.writes(book).rstrip() + '\n', encoding='utf-8', newline='\n')
    print(f'Finished {path.name}', flush=True)


if __name__ == '__main__':
    for filename in sys.argv[1:] or sorted(p.name for p in (ROOT / 'notebooks').glob('*.ipynb')):
        run(filename)
