from pathlib import Path
import sys,os
ROOT=Path(__file__).resolve().parent
for p in [ROOT.parent/'.python_packages',ROOT/'.extra_packages']:
    if p.exists():sys.path.insert(0,str(p))
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(k,'2')
def reference_path():
    canonical=Path('D:/de_tai_AI_phan_tich_tien_do_hoc_tap.md')
    return canonical if canonical.exists() else ROOT/'project_reference.md'
