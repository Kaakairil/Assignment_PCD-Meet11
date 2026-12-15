# PCD Praktik - Pertemuan 11

Python exercises for digital image segmentation. The work is organized into two
exercise folders; each contains its source scripts, input images, and saved
results.

## Requirements

- Python 3
- Packages listed in [`requirements.txt`](requirements.txt)

Install the dependencies from the repository root:

```powershell
python -m pip install -r requirements.txt
```

## Exercises

| Folder | Contents |
| --- | --- |
| [`Soal1/`](Soal1/) | Segmentation exercises, input images, and outputs in `hasil/` |
| [`Soal2/`](Soal2/) | Flower and animal segmentation exercises, input images, and outputs in `hasil/` |

Run a script from its exercise folder so its relative image paths resolve
correctly. For example:

```powershell
Set-Location Soal1
python Tugas_1.py
```

The report and assignment-material folders (`laporan&soal/`) and Python cache
files are excluded by `.gitignore`.
