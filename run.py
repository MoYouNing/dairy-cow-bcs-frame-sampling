"""Run in a new directory. Original inputs and the accompanying output snapshot stay intact."""
import argparse, shutil, sys, subprocess, csv
from pathlib import Path
HERE=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data_root',type=Path)
    p.add_argument('output',type=Path,help='A new directory, outside the data root.')
    p.add_argument('--inputs-only',action='store_true',help='Check the source records, timestamps and decoded arrays, then stop before model fitting.')
    a=p.parse_args()
    out=a.output.resolve();root=a.data_root.resolve()
    if not (root/'Dataset.xlsx').is_file():p.error('Dataset.xlsx is missing at the data root')
    if root==out or root in out.parents:p.error('Choose a new output directory outside the image archive')
    out.mkdir(parents=True,exist_ok=False)
    for file in HERE.glob('*.py'):shutil.copy2(file,out/file.name)
    def run(file,*args):
        subprocess.run([sys.executable,'-u',str(out/file),*map(str,args)],check=True,cwd=out)
    run('audit.py',root)
    def rows(path):
        with path.open(encoding='utf-8-sig',newline='') as fh:
            return list(csv.DictReader(fh))
    for sheet in ['passages.csv','timestamps.csv']:
        got=rows(out/'results'/sheet)
        want=rows(HERE/'results'/sheet)
        if got!=want:
            raise RuntimeError('Source records or decoded images differ from the study data. Compare the two copies of '+sheet)
        print('Verified',len(got),'records in',sheet,flush=True)
    if rows(out/'results'/'unmatched.csv'):
        raise RuntimeError('Check input paths in results/unmatched.csv')
    if a.inputs_only:
        print('Source verification complete.')
        return
    run('features.py')
    for part in ['forest','l1','cnn']:run('models.py',part)
    for file in ['stats_bcs.py','robustness.py','outlines.py','refit.py','diagnostics_extra.py','inference.py','breakdown.py','figures.py','check.py','check_extra.py']:run(file)
    print('Results in',out)
if __name__=='__main__':main()

